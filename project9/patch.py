"""Runtime monkey-patches that make the radeval metrics run on Apple Silicon.

Importing this module applies every patch at import time. run_radeval.py
imports it only on macOS (sys.platform == "darwin"), the platform where the
MPS backend replaces CUDA and the device redirects matter. Every patch must
be applied before any RadEval instance is constructed, because each metric
loads its model inside its constructor.

The patches are ported from basics/super_simple.py:

The radeval library only knows how to select cuda or cpu for the local GREEN
model, so GREEN.__init__ and GREEN.get_response are replaced with versions
that load the 7B weights onto Apple Silicon MPS in float16 instead of CPU in
float32 and move the generation inputs to MPS. GreenMetric._compute_raw is
replaced too: radeval 2.2.1 accepts the on_progress callback from RadEval's
progress bar but never passes it to the scorer, so the bar never advances
while GREEN generates; the replacement forwards it as on_sample_done.

The library hard-codes device="cuda" for F1CheXbert as well:
F1CheXbertMetric.__init__ builds F1CheXbert() with no device argument and
BaseBertLabeler.__init__ then moves the BERT backbone and the 14
classification heads onto CUDA, which crashes on Apple Silicon (the only
built-in fallback is cuda -> cpu, never MPS). The F1CheXbert.__init__ wrapper
redirects a "cuda" request (explicit or the default) to "mps" when CUDA is
unavailable, falling back to cpu only if MPS is also unavailable. Everything
else in the metric is device agnostic: inputs move with self.device and
sklearn/numpy scoring runs on CPU.

A second patch for f1chexbert is unrelated to the device: with sklearn >= 1.8,
_check_targets returns y_pred as a csr_matrix, so `y_true - y_pred` inside
BaseCheXbertEvaluator.forward becomes a numpy.matrix, which sklearn 1.9's
sparse-only count_nonzero cannot read (it accesses X.format directly). The
wrapper counts nonzeros on ndarray/matrix input and delegates sparse input
to the original.
"""

import os

# Let unsupported MPS ops fall back to CPU instead of raising. Must be set
# before torch is imported. setdefault keeps an existing value intact, so
# this is a no-op when run_radeval.py has already set it before importing
# this module.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import scipy.sparse as sp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from radeval.metrics import _chexbert_base
from radeval.metrics.f1chexbert.f1chexbert import F1CheXbert
from radeval.metrics.green_score.adapter import GreenMetric
from radeval.metrics.green_score.green import GREEN
from radeval.metrics.green_score.utils import clean_responses


# The radeval library only knows how to select cuda or cpu for the local
# GREEN model. These patches replace GREEN.__init__ and GREEN.get_response so
# the 7B weights load onto Apple Silicon MPS in float16 instead of CPU in
# float32, and generation inputs move to MPS (same patch as
# basics/super_simple.py). GreenMetric._compute_raw is replaced too so the
# RadEval progress bar advances while GREEN generates. All patches must be
# applied before any RadEval instance is constructed, because the model is
# loaded inside RadEval.__init__.


def _mps_green_init(self, model_name=None, output_dir=".", cpu=False, num_gpus=None):
    """Drop-in replacement for GREEN.__init__ that targets MPS."""
    self.output_dir = output_dir
    # GREEN fires on_sample_done once per batch, so a batch size of 1 is what
    # makes the progress bar advance per sample instead of jumping once at the
    # end of each 8 prompt batch (small scoring runs would never tick).
    self.batch_size = 1
    self.max_length = 2048
    self.categories = [
        "Clinically Significant Errors",
        "Clinically Insignificant Errors",
        "Matched Findings",
    ]
    self.sub_categories = [
        "(a) False report of a finding in the candidate",
        "(b) Missing a finding present in the reference",
        "(c) Misidentification of a finding's anatomic location/position",
        "(d) Misassessment of the severity of a finding",
        "(e) Mentioning a comparison that isn't in the reference",
        "(f) Omitting a comparison detailing a change from a prior study",
    ]

    self._device = "mps" if torch.backends.mps.is_available() else "cpu"
    self.cpu = self._device == "cpu"
    self.num_gpus = 0
    self._use_multi_gpu = False
    self.model = None
    self.tokenizer = None
    self.model_name = None

    if model_name:
        self.model_id = model_name
        self.model_name = model_name.split("/")[-1]

        dtype = torch.float16 if not self.cpu else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            trust_remote_code=False if "Phi" in self.model_id else True,
            device_map={"": self._device},
            dtype=dtype,  # transformers >= 5. On v4 use torch_dtype=dtype.
        )
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            add_eos_token=True,
            use_fast=True,
            trust_remote_code=True,
            padding_side="left",
        )
        self.tokenizer.chat_template = (
            "{% for message in messages %}\n"
            "{% if message['from'] == 'human' %}\n"
            "{{ '<|user|>\\n' + message['value'] + eos_token }}\n"
            "{% elif message['from'] == 'system' %}\n"
            "{{ '<|system|>\\n' + message['value'] + eos_token }}\n"
            "{% elif message['from'] == 'gpt' %}\n"
            "{{ '<|assistant|>\\n'  + message['value'] + eos_token }}\n"
            "{% endif %}\n"
            "{% if loop.last and add_generation_prompt %}\n"
            "{{ '<|assistant|>' }}\n"
            "{% endif %}\n"
            "{% endfor %}"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.clean_up_tokenization_spaces = True
        assert self.tokenizer.padding_side == "left"


def _mps_get_response(self, batch):
    """Same as GREEN.get_response but moves inputs to self._device (mps)."""
    chats = [
        [{"from": "human", "value": prompt}, {"from": "gpt", "value": ""}]
        for prompt in batch["prompt"]
    ]
    texts = [
        self.tokenizer.apply_chat_template(
            c, tokenize=False, add_generation_prompt=True)
        for c in chats
    ]
    toks = self.tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=self.max_length,
    ).to(self._device)

    outputs = self.model.generate(
        input_ids=toks["input_ids"],
        attention_mask=toks["attention_mask"],
        eos_token_id=self.tokenizer.eos_token_id,
        pad_token_id=self.tokenizer.pad_token_id,
        max_length=self.max_length,
        do_sample=False,
    )
    responses = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
    if isinstance(responses, list):
        return [clean_responses(r) for r in responses]
    return [clean_responses(responses)]


def _green_compute_raw(self, refs, hyps, on_progress=None):
    """Replacement for GreenMetric._compute_raw that keeps the progress wiring.

    radeval 2.2.1 receives on_progress here but calls the scorer without it,
    so GREEN runs with on_sample_done=None and the RadEval progress bar is
    stuck at zero until the metric finishes. Forward the callback as
    on_sample_done so the bar advances once per scored sample.
    """
    mean, std, sample_scores, _ = self._scorer(refs, hyps, on_sample_done=on_progress)
    return {"green": {
        "aggregate": mean,
        "per_sample": sample_scores,
        "detailed": {"green_std": std},
    }}


# Apply the GREEN patches before any RadEval instance is constructed.
GREEN.__init__ = _mps_green_init
GREEN.get_response = _mps_get_response
GreenMetric._compute_raw = _green_compute_raw


# The radeval library hard-codes device="cuda" for F1CheXbert as well:
# F1CheXbertMetric.__init__ builds F1CheXbert() with no device argument and
# BaseBertLabeler.__init__ then moves the BERT backbone and the 14
# classification heads onto CUDA, which crashes on Apple Silicon (the only
# built-in fallback is cuda -> cpu, never MPS). The F1CheXbert.__init__
# wrapper redirects a "cuda" request (explicit or the default) to "mps" when
# CUDA is unavailable, falling back to cpu only if MPS is also unavailable
# (same patch as basics/super_simple.py). Everything else in the metric is
# device agnostic: inputs move with self.device and sklearn/numpy scoring
# runs on CPU.
#
# A second patch for f1chexbert, unrelated to the device: with sklearn >= 1.8,
# _check_targets returns y_pred as a csr_matrix, so `y_true - y_pred` inside
# BaseCheXbertEvaluator.forward becomes a numpy.matrix, which sklearn 1.9's
# sparse-only count_nonzero cannot read (it accesses X.format directly). The
# wrapper below counts nonzeros on ndarray/matrix input and delegates sparse
# input to the original.


def _mps_device(requested):
    """Redirect a CUDA request to MPS when CUDA is not available."""
    cuda_requested = requested is None or (
        isinstance(requested, str) and requested.startswith("cuda")
    )
    if cuda_requested and not torch.cuda.is_available():
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return requested


_orig_f1chexbert_init = F1CheXbert.__init__


def _mps_f1chexbert_init(self, *, refs_filename=None, hyps_filename=None,
                         device="cuda", batch_size=64):
    device = _mps_device(device)
    _orig_f1chexbert_init(
        self,
        refs_filename=refs_filename,
        hyps_filename=hyps_filename,
        device=device,
        batch_size=batch_size,
    )


F1CheXbert.__init__ = _mps_f1chexbert_init


_orig_count_nonzero = _chexbert_base.count_nonzero


def _count_nonzero_compat(X, axis=None, sample_weight=None):
    if sp.issparse(X):
        return _orig_count_nonzero(X, axis=axis, sample_weight=sample_weight)
    arr = np.asarray(X)
    if axis is None:
        return int(np.count_nonzero(arr))
    return np.count_nonzero(arr, axis=axis)


_chexbert_base.count_nonzero = _count_nonzero_compat