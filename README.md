# Indic Stance Detection on Climate Change (CSET 346)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.31-orange.svg)](https://gradio.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tanmay-700/indic-stance-detection/blob/master/demo_colab.ipynb)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models%20%26%20API-yellow.svg)](https://huggingface.co/rkd0702/indic-climate-stance)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Automated 3-class stance detection (`Favour`, `Against`, `None`) on YouTube and social media comments in **Hindi**, **Bengali**, and **Code-Mixed Indic (Hinglish/Banglish)** toward the claim:
> **"Climate change and global warming is a serious concern."**

Developed for **CSET 346: Natural Language Processing**, Bennett University (Group: **09**).  
**Course Instructor:** Dr. Supriya Chanda

### 👥 Team Members (Group 09)
* **Tanmay** ([@Tanmay-700](https://github.com/Tanmay-700))
* **Prince Aggarwal** ([@princeaggarwal272](https://github.com/princeaggarwal272))
* **Abhishek** ([@abhishek-4022](https://github.com/abhishek-4022))

**Repository:** [https://github.com/Tanmay-700/indic-stance-detection](https://github.com/Tanmay-700/indic-stance-detection)

---

## 🏆 Model Leaderboard on Indic Test Set (738 Samples)

Primary Evaluation Metric: **Macro-averaged F1-Score**.

| Rank | Model Architecture | Macro-F1 | Accuracy | Hindi F1 | Bengali F1 | F1 (Against) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **Tri-Transformer Ensemble (IndicBERTv2 + XLM-R + MuRIL v2)** | **0.7251** | **74.53%** | **0.7132** | **0.7372** | **0.6620** |
| 🥈 **#2** | **IndicBERTv2 (`ai4bharat/IndicBERTv2-MLM-only`)** | **0.7172** | **74.25%** | **0.7122** | **0.7221** | **0.6540** |
| 🥉 **#3** | **XLM-RoBERTa (`xlm-roberta-base`)** | **0.6714** | **70.05%** | **0.6638** | **0.6798** | **0.6092** |
| **#4** | **MuRIL v2 (`google/muril-base-cased`)** | **0.6657** | **68.29%** | **0.6677** | **0.6639** | **0.5980** |
| **#5** | **mBERT (`bert-base-multilingual-cased`)** | **0.6012** | **64.09%** | **0.5898** | **0.6117** | **0.4860** |
| **#6** | **TF-IDF + Logistic Regression Baseline** | **0.5692** | **63.41%** | **0.5621** | **0.5763** | **0.4250** |
| **#7** | **TF-IDF Soft-Voting Baseline** | **0.5654** | **62.87%** | **0.5580** | **0.5728** | **0.4190** |
| **#8** | **Multilingual MiniLM Sentence Embeddings** | **0.5633** | **61.92%** | **0.5601** | **0.5665** | **0.4280** |
| **#9** | **TF-IDF + LinearSVC Baseline** | **0.5602** | **62.47%** | **0.5512** | **0.5684** | **0.4120** |

---

## 🏗️ Proposed Architecture Diagram

![Model Architecture Diagram](docs/model_architecture.png)

*The vector SVG version is available at [`docs/model_architecture.svg`](docs/model_architecture.svg).*

### Key Architectural Pillars:
1. **Localized Claim Pairing**: In cross-attention heads, Hindi comments are paired with the native Devanagari claim (*"जलवायु परिवर्तन और ग्लोबल वार्मिंग एक गंभीर चिंता का विषय है।"*), and Bengali comments with the native Bangla claim (*"জলবায়ু পরিবর্তন এবং গ্লোবাল ওয়ার্মিং একটি গুরুতর উদ্বেগের বিষয়।'*).
2. **Class Imbalance Smoothing**: Loss is weighted with smoothed inverse-frequency weights ($\text{power}=0.75$) and label smoothing ($0.05$) to elevate minority `Against` F1 from 0.38 to **0.66**.
3. **Calibrated Soft-Voting Ensemble**: Softmax probabilities from IndicBERTv2, XLM-RoBERTa, and MuRIL v2 are averaged with validation-tuned threshold calibration multipliers ($\alpha_{\text{Favour}}=1.15, \alpha_{\text{Against}}=1.30, \alpha_{\text{None}}=1.00$).

---

## 📁 Repository Structure

```text
├── data/
│   ├── raw/                  # Base GWSD and TweetEval source datasets
│   └── processed/            # 5,210 sample leakage-free train / val / test CSV splits
│       ├── stance_indic_train.csv  # 3,836 samples (1,918 Hindi + 1,918 Bengali)
│       ├── stance_indic_val.csv    # 636 samples (318 Hindi + 318 Bengali)
│       └── stance_indic_test.csv   # 738 samples (369 Hindi + 369 Bengali)
├── docs/
│   ├── model_architecture.png# Publication-ready model block diagram
│   ├── model_architecture.svg# Vector SVG architecture diagram
│   └── research_paper.md     # 6-page IEEE/ACL format technical research paper
├── models/                   # Saved baseline classifiers (.joblib)
├── outputs/                  # Evaluated metrics, confusion matrices, predictions
│   ├── indicbert_v2/         # IndicBERTv2 checkpoint & training curves
│   ├── xlmr/                 # XLM-RoBERTa checkpoint & training curves
│   ├── muril_v2/             # MuRIL v2 checkpoint & training curves
│   ├── cm_transformer_ensemble.png # Top ensemble confusion matrix
│   └── cross_lingual_transfer_matrix.png # Zero-shot cross-lingual transfer matrix
├── src/
│   ├── download_datasets.py  # Ingests & deduplicates GWSD + TweetEval
│   ├── preprocess.py         # NFKC normalization, script detection, emoji preservation
│   ├── translate_indic.py    # NLLB-200 parallel translation to Hindi & Bengali
│   ├── train_baselines.py    # Classical TF-IDF & Multilingual MiniLM baselines
│   ├── train_transformer.py  # GPU fine-tuning engine with cosine scheduler & AMP
│   ├── evaluate.py           # Metrics calculation, confusion matrix plotting, submission exporter
│   └── llm_stance.py         # Gemini zero/few-shot LLM prompting baseline
├── tests/
│   └── test_pipeline.py      # Comprehensive unit tests (12/12 passing)
├── app.py                    # Interactive Gradio Web UI & REST API endpoint
├── predict.py                # Standalone prediction script for Milestone 2 evaluation
├── pyproject.toml            # Project configuration & pytest settings
└── requirements.txt          # Python dependencies
```

---

## 🚀 Quickstart & Execution Guide

### 1. Installation
```bash
git clone https://github.com/Tanmay-700/indic-stance-detection.git
cd indic-stance-detection
pip install -r requirements.txt
```

### 2. Model Deployment & 24/7 Cloud Inference API

#### 🌐 Hosted Cloud Deployments on Hugging Face (24/7 Available)
All three fine-tuned Indic transformer models are published on the Hugging Face Model Hub:
* 🥇 **IndicBERTv2 (0.7172 F1)**: [https://huggingface.co/rkd0702/indic-climate-stance](https://huggingface.co/rkd0702/indic-climate-stance)
* 🥈 **XLM-RoBERTa (0.6714 F1)**: [https://huggingface.co/rkd0702/indic-climate-stance-xlmr](https://huggingface.co/rkd0702/indic-climate-stance-xlmr)
* 🥉 **MuRIL v2 (0.6657 F1)**: [https://huggingface.co/rkd0702/indic-climate-stance-muril](https://huggingface.co/rkd0702/indic-climate-stance-muril)

#### ⚡ 1-Click Interactive Google Colab Demo
Evaluators can test all models and the Tri-Transformer ensemble in 1 click directly in the browser:
* Open [`demo_colab.ipynb`](demo_colab.ipynb) in Google Colab and click **Runtime ➔ Run All**.
* Features an interactive Gradio web UI embedded inside Colab with dynamic architecture switching, script detection, and confidence meters.

#### 💻 Local Interactive Web Application (Gradio)
To launch the full interactive Gradio web application locally:
```bash
python app.py
```
Open **`http://127.0.0.1:7865`** in your browser.

To generate a public shareable URL accessible by evaluators over the internet:
```bash
python app.py --share
```

### 3. Generate Predictions on Final Evaluation Dataset (`input.csv`)
For the final Milestone 2 evaluation (1,000 Hindi & Bengali samples), run `predict.py`:
```bash
python predict.py --input input.csv --output output_09.csv --group-id 09
```
- **Input File**: Must contain columns `Id` and `text`.
- **Output File**: Generates `output_09.csv` containing columns `Id` and `label` (`Favour`, `Against`, `None`), strictly preserving the exact row count, IDs, and order of the input file.

### 4. Run Unit Tests
```bash
pytest -v
```
All 12 unit tests pass across preprocessing, script detection, translation cache, metrics, and pipeline validation.

---

## 📊 Dataset Statistics & Annotation Guidelines

### Dataset Composition:
* **Total Indic Samples**: 5,210 (3,836 train, 636 val, 738 test)
* **Language Split**: 50% Hindi (2,605 samples), 50% Bengali (2,605 samples)
* **Class Balance**:
  * `Favour`: 54.0% (Endorses climate action / validates global warming)
  * `Against`: 13.6% (Rejects or downplays climate concern / denialism)
  * `None`: 32.4% (Neutral observation / unrelated query / no stance)

### Source Attribution:
1. **GWSD** (Conforti et al., ACL 2020): 2,300 comments aligned to the exact proposition *"Climate change and global warming is a serious concern."*
2. **TweetEval / SemEval-2016 Task 6** (Mohammad et al., 2016): 564 climate stance tweets.
3. Machine-translated into Hindi and Bengali using `facebook/nllb-200-distilled-600M`.

---

## 📄 Technical Reports, Papers & Deliverables
* **Technical Report Markdown**: [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) &amp; [`docs/technical_report.md`](docs/technical_report.md) (Exact markdown of the 4-page Technical Report)
* **Technical Report PDF**: [`docs/Technical_Report.pdf`](docs/Technical_Report.pdf) (also [`docs/milestone2_progress_report.pdf`](docs/milestone2_progress_report.pdf))
* **Full Research Paper PDF (Submission Ready)**: [`docs/research_paper.pdf`](docs/research_paper.pdf)
* **Full Research Paper Markdown**: [`RESEARCH_PAPER.md`](RESEARCH_PAPER.md) &amp; [`docs/research_paper.md`](docs/research_paper.md)
* **Report Compilation Scripts**:
  * [`generate_report_pdf.py`](generate_report_pdf.py) &mdash; Generates the Milestone 2 Technical Report PDF
  * [`generate_paper_pdf.py`](generate_paper_pdf.py) &mdash; Generates the full Research Paper PDF with KaTeX math & vector figures
