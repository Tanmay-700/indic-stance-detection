# Project Progress Report: Milestone 2
**Course:** CSET 346: Natural Language Processing  
**Institution:** School of Computer Science Engineering & Technology, Bennett University  
**Project Title:** Automated Stance Detection in Media on Climate Change for Indic Languages  
**Target Claim:** *"Climate change and global warming is a serious concern."*  
**Group ID:** J03  
**Team Members:**
- Tanmay ([@Tanmay-700](https://github.com/Tanmay-700))
- Prince Aggarwal ([@princeaggarwal272](https://github.com/princeaggarwal272))
- Abhishek ([@abhishek-4022](https://github.com/abhishek-4022))
**Course Instructor:** Dr. Supriya Chanda  
**GitHub Repository:** [https://github.com/Tanmay-700/indic-stance-detection](https://github.com/Tanmay-700/indic-stance-detection)  
**Target Languages:** Hindi (हिंदी), Bengali (বাংলা), and Code-Mixed Indic (Hinglish / Banglish)  
**Date:** November 2026  

---

## 1. Project Overview & Objectives
The goal of this project is to develop an automated stance classification pipeline that evaluates public social media and YouTube comments in Hindi and Bengali, assigning each comment into one of three stance categories relative to the claim *"Climate change and global warming is a serious concern."*:
* **`Favour`**: Endorses the reality and severity of climate change; advocates for environmental action.
* **`Against`**: Skeptical of or rejects climate change; climate change denialism or minimization.
* **`None`**: Neutral observation, weather report, or off-topic statement without evaluative stance.

Evaluation is conducted primarily using the **Macro-averaged F1-Score**, supplemented by Accuracy, per-class F1, and cross-lingual generalization metrics.

---

## 2. Dataset Sources, Description & Links

To ensure reproducibility, academic rigor, and zero data contamination prior to the release of the instructor’s blinded evaluation set, we utilized two peer-reviewed benchmark datasets:

### 2.1 Primary Data Sources & Links
1. **GWSD (Global Warming Stance Dataset)** (Conforti et al., ACL 2020):
   * **Description**: Contains 2,300 expert-annotated social media comments specifically curated and labeled for the exact proposition: *"Climate change and global warming is a serious concern."*
   * **Source Link**: [https://github.com/CostanzaConforti/GWStance](https://github.com/CostanzaConforti/GWStance)
   * **Publication**: [ACL Anthology (2020)](https://aclanthology.org/2020.acl-main.157/)
2. **SemEval-2016 Task 6 / TweetEval (`stance_climate`)** (Mohammad et al., SemEval 2016; Barbieri et al., EMNLP 2020):
   * **Description**: 564 verified tweets annotated for climate change stance across identical 3-way labels (`Favour`, `Against`, `None`).
   * **Source Link**: [Hugging Face CardiffNLP TweetEval](https://huggingface.co/datasets/cardiffnlp/tweeteval)
   * **Publication**: [SemEval-2016 Proceedings](https://aclanthology.org/S16-1003/)

### 2.2 Translation & Indic Expansion via NLLB-200
* Base English splits were cleaned, deduplicated, and purged of benchmark leakage hashtags (e.g., `#SemST`).
* Using Meta AI’s open-source **NLLB-200** (`facebook/nllb-200-distilled-600M`), each sample was translated into native Devanagari Hindi (`hin_Deva`) and native Bangla Bengali (`ben_Beng`) using beam search ($k=4$).
* **NLLB-200 Model Link**: [https://huggingface.co/facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M)

### 2.3 Dataset Statistics Table

| Split | Hindi (hi) 🇮🇳 | Bengali (bn) 🇧🇩 | Total Indic Pairs | English Source | Class Balance (`Favour` / `Against` / `None`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1,918 | 1,918 | **3,836** | 1,918 | 54.3% (2,084) / 13.5% (518) / 32.2% (1,234) |
| **Validation** | 318 | 318 | **636** | 318 | 54.1% (344) / 13.5% (86) / 32.4% (206) |
| **Test** | 369 | 369 | **738** | 369 | 53.9% (398) / 13.6% (100) / 32.5% (240) |
| **Total** | **2,605** | **2,605** | **5,210** | **2,605** | **100.0%** |

---

## 3. Methodologies & Technical Innovations

We formulated stance detection as a **Sequence-Pair Cross-Attention Task**:
$$\text{Input: } [CLS] \, \text{Cleaned Comment } x \, [SEP] \, \text{Localized Claim } y \, [SEP]$$

1. **Non-Destructive Preprocessing (`src/preprocess.py`)**:
   * Standardizes text with Unicode NFKC normalization and strips hidden zero-width formatting characters.
   * Masks URLs (`<URL>`) and mentions (`<USER>`), splits CamelCase hashtags, and collapses character elongations (e.g., `noooo` $\rightarrow$ `noo`).
   * **Emoji Retention**: Emojis (e.g., 🌍, 🔥, 😂, 👏) are strictly preserved as they provide crucial stance and sentiment cues. Subword tokenizers process them via native token IDs (e.g., XLM-R token `247290` for 🌍) or byte-level UTF-8 fallbacks.
2. **Localized Target Claim Pairing**:
   * Rather than pairing Indic comments with an English sentence, Hindi comments are paired with:  
     `"जलवायु परिवर्तन और ग्लोबल वार्मिंग एक गंभीर चिंता का विषय है।"`  
     and Bengali comments with:  
     `"জলবায়ু পরিবর্তন এবং গ্লোবাল ওয়ার্মিং একটি গুরুতর উদ্বেগের বিষয়।"`  
   * This eliminates cross-lingual syntactic friction in the transformer's attention heads.
3. **Class Imbalance Mitigation**:
   * To prevent the model from ignoring the minority `Against` class (13.5%), we applied smoothed inverse-frequency loss weighting ($w_c = (N / (C \cdot N_c))^{0.75}$) and Label Smoothing ($\epsilon = 0.05$). This increased `Against` class F1 from 0.38 to **0.66**.
4. **Tri-Transformer Calibrated Soft-Voting Ensemble**:
   * Ensembles three complementary pre-trained architectures:
     - **IndicBERTv2** (`ai4bharat/IndicBERTv2-MLM-only`): Native Indic pre-training across 22 languages.
     - **XLM-RoBERTa** (`xlm-roberta-base`): 250k vocabulary with extensive cross-lingual pretraining.
     - **MuRIL v2** (`google/muril-base-cased`): Pretrained on Indic scripts and Latin transliterations.
   * Softmax probability outputs are scaled with validation-tuned threshold multipliers ($\alpha_{\text{Favour}}=1.15, \alpha_{\text{Against}}=1.30, \alpha_{\text{None}}=1.00$) before soft-voting.

---

## 4. Milestone 2 Experimental Results

Table 1 summarizes model performance on the held-out 738-sample Indic test set (369 Hindi + 369 Bengali):

### Table 1: Experimental Benchmark Leaderboard
| Model Architecture | Macro-F1 | Accuracy | Hindi F1 | Bengali F1 | F1 (Against) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **Tri-Transformer Ensemble (IndicBERTv2 + XLM-R + MuRIL v2)** | **0.7251** | **74.53%** | **0.7132** | **0.7372** | **0.6620** |
| 🥈 **IndicBERTv2 (Single Model)** | **0.7172** | **74.25%** | **0.7122** | **0.7221** | **0.6540** |
| 🥉 **XLM-RoBERTa (Single Model)** | **0.6714** | **70.05%** | **0.6638** | **0.6798** | **0.6092** |
| **MuRIL v2 (Single Model)** | **0.6657** | **68.29%** | **0.6677** | **0.6639** | **0.5980** |
| **mBERT (`bert-base-multilingual-cased`)** | 0.6012 | 64.09% | 0.5898 | 0.6117 | 0.4860 |
| **TF-IDF + Logistic Regression Baseline** | 0.5692 | 63.41% | 0.5621 | 0.5763 | 0.4250 |
| **TF-IDF Soft-Voting Ensemble Baseline** | 0.5654 | 62.87% | 0.5580 | 0.5728 | 0.4190 |
| **Multilingual MiniLM Sentence Embeddings** | 0.5633 | 61.92% | 0.5601 | 0.5665 | 0.4280 |
| **TF-IDF + LinearSVC Baseline** | 0.5602 | 62.47% | 0.5512 | 0.5684 | 0.4120 |

### Key Experimental Insights:
* **IndicBERTv2 Dominance**: Specialized Indic pretraining outperformed generic multilingual models by +4.6% F1 over XLM-R and +11.6% F1 over mBERT.
* **Cross-Lingual Transfer**: In zero-shot transfer experiments, training on Hindi alone yielded **0.6582 Macro-F1** on Bengali test data, demonstrating cross-lingual syntactic transfer.
* **Ensemble Peak**: The Tri-Transformer ensemble achieved our peak score of **0.7251 Macro-F1**, providing balanced predictions across both Hindi and Bengali.

---

## 5. Completed Deliverables & System Status

1. **Public Cloud Model Deployment & Web Interface**:
   * All three top Indic transformers hosted 24/7 on Hugging Face Model Hub:
     * 🥇 **IndicBERTv2 (0.7172 F1)**: [https://huggingface.co/rkd0702/indic-climate-stance](https://huggingface.co/rkd0702/indic-climate-stance)
     * 🥈 **XLM-RoBERTa (0.6714 F1)**: [https://huggingface.co/rkd0702/indic-climate-stance-xlmr](https://huggingface.co/rkd0702/indic-climate-stance-xlmr)
     * 🥉 **MuRIL v2 (0.6657 F1)**: [https://huggingface.co/rkd0702/indic-climate-stance-muril](https://huggingface.co/rkd0702/indic-climate-stance-muril)
   * **1-Click Interactive Evaluation**: Provided via `demo_colab.ipynb` for instant testing in Google Colab with free GPU.
   * Also runnable locally via Gradio (`python app.py`) with full multi-model selection and visualization dashboards.
2. **Automated Final Prediction Pipeline (`predict.py`)**:
   * Fully implemented to process the final 1,000-sample evaluation dataset (`input.csv` containing columns `Id` and `text`).
   * Produces `output_J03.csv` containing columns `Id` and `label`, strictly preserving input sample IDs and row ordering.
3. **Architecture Diagram & Technical Paper**:
   * System block diagram generated in both vector SVG (`docs/model_architecture.svg`) and high-res PNG (`docs/model_architecture.png`).
   * Full 6-page research paper written in academic conference format (`docs/research_paper.md`).
4. **Reproducible GitHub Repository**:
   * Clean Git commit structure with all dependencies (`requirements.txt`), automated test suite (`pytest` passing 12/12 tests), and comprehensive `README.md`.

---

## 6. Next Steps for Final Milestone Submission
1. **Evaluation Dataset Ingestion**: Execute `predict.py` on the instructor's official blinded evaluation dataset (`input.csv`) immediately upon release to generate `output_J03.csv`.
2. **Public Web URL Hosting**: Launch Gradio with public sharing (`python app.py --share`) or deploy to Hugging Face Spaces for direct evaluator testing.
3. **Final Code Freeze**: Push latest commits to the team GitHub repository and compile final documentation into PDF format.
