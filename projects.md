# CP8321 — Fall 2026 Mini Projects: Outline of the 9 Projects

**Source document:** `CP8321 - Fall2026-miniproejcts-Final.pdf`
**Presenters:** Alex Dela Cruz & Kayvan Tirdad (Projects 1–6); Shermineh Ghasemi (Projects 7–9)

## Background

- **Projects 1–6** centre on prostate cancer histopathology using Whole Slide Images (WSIs) — gigapixel digital scans of stained tissue sections analysed at patch/tile level.
  - **PANDA dataset** (Bulten et al., Nat. Med. 2022): 10,616 H&E-stained prostate WSIs, labelled Benign (non-tumor) and Gleason Grade 1–5. Used by Projects 1–3.
  - **SICAPv2 dataset** (Mendeley data): patch-level prostate images labelled Benign, Gleason 3, 4, 5. Used by Projects 4–6.
- **Projects 7–9** shift to **radiology report generation**: the fixed report structure (Indication, Technique, Comparison, Findings, Impression) makes it a natural ML target, with Findings → Impression as a free supervised task.

## Summary Table

| # | Project | Dataset | Final Deliverable |
|---|---------|---------|-------------------|
| 1 | xMIL Interpretability on AttenMIL | PANDA (WSIs + expert pixel-level masks) | AttenMIL model + xMIL instance attribution scores/heatmaps, quantitatively evaluated with IoU and AUPC against expert masks |
| 2 | MedGemma Pathology Report Generation & Cancer Grading | PANDA (WSIs → patches) | Pipeline: MedGemma-generated pathology reports feeding a downstream transformer that predicts ISUP grade (Accuracy, Precision, Recall) |
| 3 | MedGemma for Patch of Interest Classification | PANDA (patches, cancerous vs non-cancerous) | Binary cancer-detection performance comparison: zero-shot MedGemma vs custom-trained baseline transformer (Accuracy, Precision, Recall) |
| 4 | Automated Gleason Grading with Deep Learning and ROI Detecting | SICAPv2 (Benign, Gleason 3, 4, 5) | Trained model + evaluation results, Grad-CAM visual explanations, documented code/analysis, final report (PDF); optional GitHub repo or Colab notebook |
| 5 | Self-Supervised Learning for Histopathology | SICAPv2 (unlabeled + labeled portions) | SSL-pretrained model (e.g., SimCLR/MoCo) fine-tuned on cancer detection / Gleason grading / tumor segmentation, with comparison against scratch-trained baselines |
| 6 | Patch-Level Gleason Grading with Uncertainty Quantification | SICAPv2 (Benign, Gleason 3, 4, 5) | Classifier outputting class probabilities + confidence/uncertainty (MC dropout, ensembles, or Bayesian CNN); uncertainty–correctness analysis, high- vs low-certainty confusion matrices, uncertainty heatmaps, optional selective prediction and temperature scaling |
| 7 | Does Supervising the Reasoning Trace Help? | MedReason (32,682), medical-o1-reasoning-SFT (90,120), ReasonMed (370,000, subsampled) — all open on Hugging Face; Qwen 2.5 3B instruct | Three training arms (zero-shot base, SFT on answers, SFT on answers + reasoning traces) compared; hand-in: accuracy split by knowledge-heavy vs reasoning-heavy benchmarks, plus read/sorted traces (right answer ± sound vs broken reasoning) |
| 8 | Evaluating Reports Across Modalities and Anatomies | RaTE-Eval (human-rated reports), RadEval expert set + toolkit (16 metrics), ReXGradient-160K (160K chest X-ray studies) | The metric itself, not a generator: a quality score per (candidate, reference) report pair, judged by correlation with expert ratings; hand-in: fitted equation over RadEval metrics with reported weights, or a proposed metric / calibrated JEV model (Qwen 2.5 3B) |
| 9 | Vision-Language SFT: Does the Image Earn Its Place? | Open-i / IU-Xray (7,470 images, 3,955 reports), ROCOv2 (79,789 images, 7 modalities), ReXGradient-160K; scored with RadEval (16 metrics); Qwen2.5-VL-3B-Instruct | SFT of a small VLM (frozen vision encoder, trained projector, LoRA'd LLM) in three arms — text-only, image-only, both — plus a mismatched-image control; hand-in: cross-metric analysis (lexical, clinical, judge metrics) with the disagreements between metrics as the finding |

---

## Project 1 — xMIL Interpretability on AttenMIL

- **Dataset:** PANDA challenge — H&E-stained prostate WSIs (10,616 slides; Benign, Gleason 1–5), with pixel-level expert ground-truth annotations as the interpretability baseline.
- **Description:** Train an Attention-based Multiple Instance Learning (AttenMIL) model on PANDA WSIs, then apply **xMIL** (Layer-wise Relevance Propagation adapted for MIL) to quantitatively evaluate patch-level interpretability. Workflow: (1) extract WSI patch features using the UNI foundation model, (2) train AttenMIL, (3) implement xMIL propagation, (4) map relevance evidence to instance-wise explanations.
- **Final deliverable:** A trained AttenMIL model with xMIL-based instance attribution scores and instance-wise explanation heatmaps, quantitatively evaluated against pixel-level expert masks using **IoU** and **AUPC**.
- **Key references:** Bulten et al. (PANDA, Nat. Med. 2022); Hense et al. (xMIL, NeurIPS 2024); Lai et al. (AttenMIL, ICML 2018); Chen et al. (UNI, arXiv 2023).

## Project 2 — MedGemma Pathology Report Generation & Cancer Grading

- **Dataset:** PANDA challenge — prostate WSIs; patches extracted from the slides.
- **Description:** Build an automated pipeline that leverages vision-language models for histopathology: (1) extract image patches from WSIs, (2) use Google's **MedGemma** (medical VLM with digital pathology capability) to generate pathology reports on the patches, (3) train a downstream transformer on these textual reports, (4) predict final ISUP grades.
- **Final deliverable:** An end-to-end pipeline producing MedGemma-generated reports and a text-based transformer classifier predicting prostate cancer (ISUP) grade, evaluated with **Accuracy, Precision, Recall**.
- **Key references:** Bulten et al. (PANDA); Sellergren et al. (MedGemma technical report, 2025); Vaswani et al. (Attention is All You Need).

## Project 3 — MedGemma for Patch of Interest Classification

- **Dataset:** PANDA challenge — patches prepared for a binary cancerous vs non-cancerous classification task.
- **Description:** Evaluate a vision-language model on a binary histopathology classification task: (1) prepare the patch dataset, (2) test **MedGemma zero-shot**, (3) train a custom baseline transformer classifier, (4) compare binary performance.
- **Final deliverable:** A quantitative comparison of zero-shot MedGemma versus the custom-trained baseline transformer for detecting cancerous tissue patches, reported with **Accuracy, Precision, Recall**.
- **Key references:** Bulten et al. (PANDA); Sellergren et al. (MedGemma); Vaswani et al. (Attention is All You Need).

## Project 4 — Automated Gleason Grading with Deep Learning and ROI Detecting

- **Dataset:** **SICAPv2** (Prostate Cancer Histopathology, Mendeley) — patch-level images labelled Benign, Gleason 3, 4, 5.
- **Description:** Develop a deep learning model (CNN or Vision Transformer) to classify prostate histopathology images into Gleason patterns, and use explainability methods to identify the regions of the image most important for the model's decisions (ROI). Workflow: understand Gleason grading → preprocess/augment SICAPv2 → train and compare CNNs (ResNet, EfficientNet) and ViTs → explainability via Grad-CAM and attention-difference analysis across grades.
- **Final deliverable (explicitly listed in the document):**
  - Trained model with evaluation results (Accuracy, F1, quadratic weighted kappa)
  - Visual explanations using Grad-CAM
  - Well-documented code and analysis
  - Final project report (PDF)
  - (Optional) GitHub repo or Colab notebook
- **Key references:** Litjens et al. (2020); Arvaniti et al. (2019); Hammouda et al. (2023); Bulten et al. (2019); Butt et al. (2024); general AI-for-prostate review (2022).

## Project 5 — Self-Supervised Learning for Histopathology

- **Dataset:** **SICAPv2** (Mendeley) — unlabeled portions used for pre-training; labeled portions for fine-tuning.
- **Description:** Apply self-supervised learning to histopathology images: implement contrastive learning (e.g., **SimCLR, MoCo**) on the unlabeled data, fine-tune the pretrained model on downstream tasks (cancer detection, Gleason grading, or tumor segmentation), and evaluate how much SSL pre-training improves performance over models trained from scratch.
- **Final deliverable:** An SSL-pretrained model (contrastive) fine-tuned on a chosen SICAPv2 downstream task, with a performance comparison against from-scratch baselines demonstrating the benefit of domain-specific pre-training.
- **Key references:** Ciga, Xu & Martel (2020); Stacke et al. (2021); Ashrafi Fashi et al. (2022); Kang et al. (2023); prostate-SSL gigapixel work (2023); Efficient Self-Supervised Grading (arXiv 2501.15520); Wu et al. (ICCV 2023).

## Project 6 — Patch-Level Gleason Grading with Uncertainty Quantification

- **Dataset:** **SICAPv2** (Mendeley) — patches labelled Benign, Gleason 3, 4, 5.
- **Description:** Train a CNN (e.g., ResNet-18, EfficientNet) to classify patches into 4 categories, and augment each prediction with an uncertainty estimate (Monte Carlo dropout, Deep Ensembles, or Bayesian CNN with variational inference). Then correlate uncertainty with prediction correctness, visualize high- vs low-certainty behaviour, and (bonus) implement selective prediction with a confidence threshold. Optional add-ons: temperature scaling for calibration, OOD detection, and a reject/refer-to-pathologist classifier.
- **Final deliverable:** A classifier outputting class probabilities plus a confidence score (e.g., entropy or output std. dev.), with evaluation via Accuracy, confusion matrices, per-class AUC; uncertainty–correctness correlation analysis; confusion matrices split by certainty; uncertainty heatmaps for sample patches; optionally selective prediction and calibrated predictions.

## Project 7 — Does Supervising the Reasoning Trace Help?

- **Dataset:** All open on Hugging Face (no credentialing):
  - **MedReason** — 32,682 examples (training; knowledge-graph traces)
  - **medical-o1-reasoning-SFT** — 90,120 rows (training; verifier-checked traces)
  - **ReasonMed** — 370,000 examples (scale; subsample only)
  - Model: **Qwen 2.5 3B instruct**
- **Description:** An ablation study on medical QA report generation. Train three models on the same data and the same compute: (1) base model zero-shot, (2) SFT on answers (Findings & Impression only), (3) SFT on answers plus reasoning traces. The comparison is designed to separate the effect of the reasoning trace from format and from distilled knowledge.
- **Final deliverable ("Hand in"):**
  - Accuracy split by knowledge-heavy versus reasoning-heavy benchmarks across the three arms
  - A set of traces read and sorted into categories: right answer with sound reasoning, right answer with broken reasoning, and the reverse
- **Key references:** Hartung et al. (2020); Radiology-LLaMA2 (2023); semantic-consistency uncertainty for report generation (NAACL 2025); RadEval; Qwen technical report; chain-of-thought prompting (NeurIPS 2022); R2GenCSR (2024).

## Project 8 — Evaluating Reports Across Modalities and Anatomies

- **Dataset / tooling:**
  - **RaTE-Eval** — human-rated reports spanning several modalities and anatomies
  - **RadEval expert set** — expert error annotations released with the framework
  - **RadEval toolkit** — sixteen baseline metrics behind one interface
  - **ReXGradient-160K** — 160,000 chest X-ray studies with free-text reports (3 health systems, 79 sites; open on Hugging Face)
- **Description:** The subject is automatic *evaluation* of generated radiology reports — "build the metric, not the generator." Given a candidate report and a reference, the system outputs a quality score, and the metric is judged by how well its scores correlate with expert radiologist ratings on a held-out set, reported per modality and per anatomy.
- **Final deliverable ("Hand in"):** A report-quality scoring metric — either an equation fitted over RadEval's metrics against the expert ratings (with the weights reported), a metric of your own proposal, or a calibrated JEV model (Qwen 2.5 3B).
- **Key reference:** Yu et al. (Patterns, 2023) — ReXGradient / chest X-ray report generation evaluation.

## Project 9 — Vision-Language SFT: Does the Image Earn Its Place?

- **Dataset:**
  - **Open-i / IU-Xray** — 7,470 images, 3,955 reports (main train and test; free download, images paired with findings and impression)
  - **ROCOv2** — 79,789 captioned images across 7 modalities (optional warm-up or cross-modality probe)
  - **ReXGradient-160K** — 160,000 studies, 109,487 patients (chest X-ray studies with free-text reports)
  - **RadEval** — 16 metrics (scoring, the same metrics across all arms)
  - Model: **Qwen2.5-VL-3B-Instruct**
- **Description:** Supervised fine-tuning of a small open vision-language model on radiology reports: freeze the vision encoder, train the projector, and apply LoRA to the language model. The question is whether the image earns its place — three arms: text-only, image-only, and both, with a mismatched-image control.
- **Final deliverable ("Hand in"):** Cross-metric analysis: the three arms scored under a lexical, a clinical, and a judge metric, with the disagreements between them as the finding; the mismatched-image condition is demoted to a control.
- **Key reference:** Bannur et al. (Maira-2: Grounded radiology report generation, arXiv 2024).

---

## Contact Information

| Projects | Contact |
|----------|---------|
| 1–3 | Alex Dela Cruz — adelacru@torontomu.ca |
| 4–6 | Kayvan Tirdad — tirdad@torontomu.ca |
| 7–9 | Shermineh Ghasemi — shermineh.ghasemi@torontomu.ca |
