# AI-Deepfake-Detection-Study
Research and implementation study of AI-based deepfake detection techniques, datasets, model architectures, and cybersecurity implications.
<div align="center">

# 🔍 AI Deepfake Detection Study

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)]()

> A comprehensive, beginner-friendly research study on AI-based deepfake detection — covering definitions, methods, datasets, architectures, and cybersecurity implications.

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [What Are Deepfakes?](#-what-are-deepfakes)
- [Types of Deepfake Manipulations](#-types-of-deepfake-manipulations)
- [Detection Approaches](#-detection-approaches)
- [Datasets](#-datasets)
- [Model Architectures](#-model-architectures)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
- [Project Roadmap](#-project-roadmap)
- [Evaluation Metrics](#-evaluation-metrics)
- [Challenges & Limitations](#-challenges--limitations)
- [Cybersecurity Implications](#-cybersecurity-implications)
- [References](#-references)

---

## 🧠 Overview

This repository is a **research-driven study** on detecting AI-generated synthetic media (deepfakes) using machine learning and digital forensics techniques. The project is structured for reproducibility, learning, and gradual improvement — from data preprocessing pipelines to advanced model architectures.

**Key Objectives:**
- Understand how deepfakes are created and what artifacts they leave
- Implement and benchmark detection models (CNNs, ViTs, spatio-temporal models)
- Evaluate against established public datasets (FaceForensics++, Celeb-DF, DFDC)
- Explore cybersecurity implications of deepfake technology

---

## 🎭 What Are Deepfakes?

**Deepfakes** are AI-generated images, videos, or audio that convincingly depict people saying or doing things they never did. The term derives from *"deep learning"* + *"fake"*.

They are primarily created using **Generative Adversarial Networks (GANs)**:
- A **Generator** synthesizes fake media
- A **Discriminator** attempts to identify fakes
- Through adversarial training, the generator produces increasingly realistic forgeries

Common creation techniques include **face swapping**, **source re-enactment**, **voice cloning**, and **lip-sync manipulation** — all exploiting modern neural architectures like GANs, autoencoders, and CNNs.

---

## 🗂️ Types of Deepfake Manipulations

| Type | Description |
|---|---|
| **Identity Swap (Face Swap)** | Replaces one person's face in a video with another's |
| **Face Reenactment** | Transfers facial expressions/movements across identities |
| **Attribute Manipulation** | Alters facial attributes (age, hair, expression) without changing identity |
| **Entire Face Synthesis** | Generates a completely synthetic face from scratch (e.g., StyleGAN) |

---

## 🔬 Detection Approaches

Detection models learn to classify media as *real* or *fake* by training on labeled examples. Modern approaches are categorized as:

### 1. CNN-Based Classification
Convolutional Neural Networks (e.g., **Xception**, **EfficientNet**, **ResNet**) analyze spatial pixel patterns in frames and output a real-vs-fake probability. Straightforward, well-studied, and a strong baseline.

### 2. Spatio-Temporal Models
Hybrid **CNN + LSTM/GRU** or **3D-CNN** architectures capture *temporal inconsistencies* across video frames — subtle unnatural movements, blinking anomalies, or face tracking drift.

### 3. Frequency-Domain Analysis
Applies **Fourier transforms** to expose unnatural frequency artifacts that are invisible to the human eye. Particularly effective at detecting GAN-generated content which leaves spectral fingerprints.

### 4. Vision Transformers (ViT)
Self-attention mechanisms capture **global patterns** across an entire image, unlike CNNs which focus locally. ViT-based detectors represent the current state-of-the-art as of 2024–2025.

> 💡 **Best Practice:** Combining approaches (e.g., CNN spatial features + transformer temporal context) typically outperforms single-stream models.

---

## 📦 Datasets

| Dataset | Real Videos | Fake Videos | Notes |
|---|---|---|---|
| **FaceForensics++** | 1,000 (YouTube) | 1,000 per method (4 methods) | Standard benchmark; multiple manipulation types |
| **Celeb-DF (v2)** | 590 | 5,639 | High-quality fakes; hundreds of identities |
| **DFDC (Google/Jigsaw)** | 2,100+ actors | 3,000+ | Mixed lighting/compression; competition dataset |
| **DeepFakeTIMIT / UADFV** | ~50–500 | ~50–500 | Early, smaller sets; good for prototyping |

**Recommendation for beginners:** Start with a subset of **FaceForensics++** (well-documented and widely cited), then expand to **Celeb-DF** for higher-quality and more diverse fakes.

---

## 🏗️ Model Architectures

| Model | Parameters | Best For | Notes |
|---|---|---|---|
| **XceptionNet** | ~20M | Frame-level detection | DFDC challenge baseline; strong default |
| **EfficientNet-B4** | ~19M | Accuracy-efficiency tradeoff | Excellent on Celeb-DF |
| **EfficientNet-B0/B1** | ~5–7M | Low-resource environments | Good for prototyping |
| **ResNet-50/101** | ~25–45M | General image classification | Widely pretrained weights |
| **CNN + LSTM** | Variable | Video-level temporal detection | More complex; captures motion artifacts |
| **Vision Transformer (ViT)** | Variable | State-of-the-art detection | Requires more data/compute |

**Getting started:** Fine-tune a pretrained **Xception** or **EfficientNet-B0** on cropped face images as your first working model.

---

## 📁 Repository Structure

The present repository contains the study README, license, and a small executable evaluation example with tests. The larger research layout below is a **planned structure**; the notebooks, training scripts, datasets, model weights and results shown here are not currently checked in.

```
AI-Deepfake-Detection-Study/
│
├── README.md
├── examples/binary_metrics.py    # Runnable synthetic metrics example
├── tests/test_binary_metrics.py # Unit tests for the example
│
├── datasets/
│   └── download_scripts/          # Scripts to fetch dataset subsets
│   └── metadata/                  # Dataset descriptions and links
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_baseline_model_cnn.ipynb
│   ├── 04_temporal_model_cnn_lstm.ipynb
│   └── 05_evaluation_and_metrics.ipynb
│
├── src/
│   ├── train.py                   # Model training script
│   ├── evaluate.py                # Evaluation and metrics
│   ├── predict.py                 # Inference on new videos/images
│   └── utils.py                   # Helper functions
│
├── research/
│   ├── literature_review.md
│   └── paper_summaries/
│       ├── FaceForensics++_summary.md
│       ├── CelebDF_summary.md
│       └── ViT_deepfake_survey.md
│
├── models/
│   └── best_model.h5              # Saved model weights (gitignored if large)
│
├── results/
│   ├── metrics.csv
│   └── plots/                     # ROC curves, confusion matrices, Grad-CAMs
│
├── .gitignore
└── LICENSE
```

---

## ⚙️ Installation & Setup

### Run the current evaluation example

Python 3.8+ is sufficient; no third-party packages, datasets, credentials, or GPU are required.

```bash
git clone https://github.com/AkshatSingh-CS/AI-Deepfake-Detection-Study.git
cd AI-Deepfake-Detection-Study
python examples/binary_metrics.py
python -m unittest discover -s tests
```

The example uses six invented real/fake labels and scores to calculate the confusion matrix, accuracy, precision, recall, F1 and false-positive rate at a threshold of 0.5. It is a metrics demonstration, not a trained deepfake detector or a benchmark result. Undefined ratios are printed as JSON null.

### Planned model workflow

Once preprocessing and training code are added, document the tested Python version, exact dependencies, authorized dataset acquisition and preprocessing commands. The planned workflow uses libraries such as TensorFlow/PyTorch, OpenCV, NumPy and scikit-learn; there is no checked-in requirements file for these yet. Dataset providers' access conditions must be respected.

---

## 🗺️ Project Roadmap

The historical progress checklist reflects project planning; completed stages are not independently reproducible from the currently committed files. A checked-in synthetic metrics example is now available, but it does not establish trained model performance.

- [x] **Phase 1 — Setup & Data Collection**
  - Environment setup, library installation
  - Download dataset samples (50 real + 50 fake to prototype)

- [x] **Phase 2 — Data Preprocessing**
  - Extract frames from videos (1 fps)
  - Detect and crop faces using OpenCV/dlib
  - Resize to 224×224; organize into `/real` and `/fake` folders

- [ ] **Phase 3 — Baseline CNN Model**
  - Fine-tune pretrained Xception or EfficientNet-B0
  - Train on 80/20 split; monitor loss and accuracy
  - Save best model checkpoint

- [ ] **Phase 4 — Evaluation**
  - Compute Accuracy, Precision/Recall, F1-Score, ROC AUC
  - Generate confusion matrix and ROC curve plots
  - Log per-class error analysis

- [ ] **Phase 5 — Model Improvements**
  - Data augmentation (flip, rotate, color jitter)
  - Upgrade to EfficientNet-B4 or deeper model
  - Aggregate frame-level predictions to video-level (majority vote / averaging)

- [ ] **Phase 6 — Advanced Extensions**
  - Implement CNN + LSTM for temporal detection
  - Apply FFT-based frequency analysis on frames
  - Experiment with Vision Transformer (ViT)

- [ ] **Phase 7 — Documentation & Sharing**
  - Complete research paper summaries in `/research`
  - Finalize README with results tables
  - Add Grad-CAM visualizations for explainability

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| **Accuracy** | (TP + TN) / Total — general correctness |
| **Precision** | TP / (TP + FP) — of flagged fakes, how many were truly fake |
| **Recall** | TP / (TP + FN) — of all actual fakes, how many were caught |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **ROC AUC** | Area under the ROC curve — threshold-independent separability |
| **EER** | Equal Error Rate — where FPR equals FNR |
| **Confusion Matrix** | Full breakdown of TP, TN, FP, FN counts |

> Primary metric used in literature: **ROC AUC**. Reported alongside Accuracy and F1-Score for completeness.

For reproducible evaluation, define fake media as the positive class. Select the decision threshold on validation data only, then freeze it before evaluating held-out test data. When frames are extracted from a video, keep all frames from that source in the same split to avoid leakage; where relevant, separate identities and manipulation sources as well. Report frame-level and video-level results separately. The [synthetic metrics example](examples/binary_metrics.py) demonstrates threshold-dependent metrics only; it does not estimate ROC AUC or EER.

---

## ⚠️ Challenges & Limitations

| Challenge | Description |
|---|---|
| **Generalization (Domain Gap)** | Models trained on one dataset may fail on new deepfake types |
| **Adversarial Evolution** | Generators continuously improve, making artifacts subtler over time |
| **Resource Constraints** | Video models are computationally heavy; multi-frame processing is memory-intensive |
| **Demographic Bias** | Detectors may underperform on certain ethnicities or lighting conditions |
| **Explainability** | Deep models are black boxes; Grad-CAM visualization helps but is limited |
| **Legal & Ethical Issues** | Dataset usage involves real people's faces; comply with dataset terms of use |

---

## 🔐 Cybersecurity Implications

Deepfakes represent an emerging and serious cybersecurity threat:

- **Identity Fraud & Impersonation** — Cloned executive voices used in vishing scams; losses forecast up to **$40 billion by 2027** (Group-IB, 2025)
- **Phishing & Vishing** — Highly realistic voice/video phishing attacks that bypass human detection
- **Misinformation** — Fabricated statements from politicians or executives used for market manipulation and disinformation
- **Extortion & Blackmail** — Non-consensual synthetic media used to coerce victims
- **Forensic Undermining** — Faked surveillance or evidence video erodes trust in digital records

This project contributes to the **defensive side** of this landscape — developing detection capabilities that help individuals, platforms, and organizations identify synthetic media before harm occurs.

---

## 📚 References

1. Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
2. Li et al., *Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics*, CVPR 2020.
3. Yasser et al., *Deepfake Detection Using EfficientNet and XceptionNet*, ICICIS 2023.
4. Wang et al., *A Timely Survey on Vision Transformer for Deepfake Detection*, ArXiv 2024.
5. Kim et al., *Pixel-wise Temporal Frequency-based Deepfake Detection*, ArXiv 2025.
6. Huang et al. (Group-IB), *Deepfake Vishing and Voice Scams*, 2025.

---

## 🛠️ Tools & Libraries

| Category | Tools |
|---|---|
| **Deep Learning** | TensorFlow/Keras, PyTorch |
| **Computer Vision** | OpenCV, dlib, face_recognition |
| **Data Processing** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Evaluation** | scikit-learn |
| **Video Processing** | ffmpeg, moviepy |
| **Development** | Jupyter Notebook, Google Colab |
| **Version Control** | Git, GitHub |

---

<div align="center">

**Built as part of a cybersecurity & AI research initiative.**  
*Contributions, issues, and suggestions are welcome.*

⭐ Star this repository if you find it useful!

</div>
