import json
import sys

from radeval import RadEval

# Workaround for radeval 2.2.1: its vendored RadGraph code still uses
# absolute imports of the old top-level name "RadEval" (e.g.
# `from RadEval.metrics.radgraph._vendor.allennlp.data import ...`), but the
# installed distribution only registers the lowercase `radeval` package.
# Alias the old name to the installed package so those imports resolve
# without modifying the installed package. Must run before RadEval(...)
# constructs the radgraph metric (its imports are lazy, inside __init__).
sys.modules.setdefault("RadEval", sys.modules["radeval"])

refs = [
    "Mild cardiomegaly with small bilateral pleural effusions and basilar atelectasis.",
    "No pleural effusions or pneumothoraces.",
]
hyps = [
    "Mildly enlarged cardiac silhouette with small pleural effusions and dependent bibasilar atelectasis.",
    "No pleural effusions or pneumothoraces.",
]

evaluator = RadEval(metrics=["radgraph", "bleu"])
results = evaluator(refs=refs, hyps=hyps)
print(json.dumps(results, indent=4))
