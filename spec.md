IU-Xray Dataset: https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/IU-Xray.md

Open-i: https://openi.nlm.nih.gov/faq?download=true

ROCOv2: https://huggingface.co/datasets/eltorio/ROCOv2-radiology

ReXGradient-160K: https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K

RadEval, where is this dataset?

Model in Question: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct

- **Description:** Supervised fine-tuning of a small open vision-language model on radiology reports: freeze the vision encoder, train the projector, and apply LoRA to the language model. The question is whether the image earns its place — three arms: text-only, image-only, and both, with a mismatched-image control.
- **Final deliverable ("Hand in"):** Cross-metric analysis: the three arms scored under a lexical, a clinical, and a judge metric, with the disagreements between them as the finding; the mismatched-image condition is demoted to a control.
