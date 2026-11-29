# CSET 346: Natural Language Processing
## Milestone 2 Technical Report
### Automated Stance Detection in Media on Climate Change for Indic Languages

**Institution:** School of Computer Science Engineering & Technology | Bennett University, Greater Noida, UP · **Group ID:** 09  
**Target Claim:** “Climate change and global warming is a serious concern.”  
**Target Languages:** Hindi (हिन्दी), Bengali (বাংলা), Code-Mixed Indic  
**Authors:** Tanmay (@Tanmay-700), Prince Aggarwal (@princeaggarwal272), Abhishek (@abhishek-4022)  
**Instructor:** Dr. Supriya Chanda · **Date:** November 2026  
**Code & Artifacts:** [github.com/Tanmay-700/indic-stance-detection](https://github.com/Tanmay-700/indic-stance-detection)  
**Models:** [huggingface.co/rkd0702](https://huggingface.co/rkd0702)  

---

## 1. PROJECT OVERVIEW & OBJECTIVES

The goal of this project is to develop an automated stance classification pipeline that evaluates public social media and YouTube comments in Hindi and Bengali, assigning each comment to one of three stance categories relative to the claim “Climate change and global warming is a serious concern.”

* **Favour**: Endorses the reality and severity of climate change; advocates for environmental action.
* **Against**: Skeptical of or rejects climate change; denialism or minimization.
* **None**: Neutral observation, weather report, or off-topic statement without evaluative stance.

**Annotation guidelines.** Favour covers explicit or implicit endorsement: fear of global warming, advocating renewable energy, condemning deforestation, or demanding carbon reductions. Against covers rejecting, ridiculing or downplaying the claim: denialism (“Global warming is a hoax”), conspiracy theories (“Weather changes naturally”), or arguments that environmental policy harms economic growth. None covers neutral weather observations (“It is raining in Delhi today”), off-topic discussion, and general queries with no stance polarity.

**Stance is not sentiment.** A cynical comment such as “Humans are polluting the Earth as if it has to be rented tomorrow! 😂” carries negative emotion but is clearly in Favour of the claim. This is why the task is framed as comment–claim pairing rather than sentiment polarity, and why sarcasm and emojis matter.

Evaluation uses the Macro-averaged F1-Score as the primary metric, supplemented by Accuracy, per-class F1, and cross-lingual generalization metrics.

---

## 2. DATASET SOURCES, DESCRIPTION & LINKS

To ensure reproducibility, academic rigor, and zero data contamination before the release of the instructor’s blinded evaluation set, we used two peer-reviewed benchmark datasets.

### 2.1 Primary Data Sources & Links

1. **GWSD (Global Warming Stance Dataset; Conforti et al., ACL 2020)**
   * **Description**: 2,300 expert-annotated social media comments curated and labeled for the exact proposition “Climate change and global warming is a serious concern.”
   * **Source link**: [https://github.com/CostanzaConforti/GWStance](https://github.com/CostanzaConforti/GWStance)
   * **Publication**: ACL Anthology

2. **SemEval-2016 Task 6 / TweetEval (`stance_climate`; Mohammad et al., SemEval 2016; Barbieri et al., EMNLP 2020)**
   * **Description**: 564 verified tweets annotated for climate change stance with identical 3-way labels (Favour, Against, None).
   * **Source link**: Hugging Face, CardiffNLP TweetEval
   * **Publication**: SemEval-2016 Proceedings

### 2.2 Translation & Indic Expansion via NLLB-200

* Base English splits were cleaned, deduplicated, and purged of benchmark-leakage hashtags (e.g., `#SemST`).
* Using Meta AI’s open-source **NLLB-200** (`facebook/nllb-200-distilled-600M`), each sample was translated into native Devanagari Hindi (`hin_Deva`) and native Bangla Bengali (`ben_Beng`) with beam search, $k = 4$.
* The two corpora were unified and deduplicated, then split with stratification into English base sets of 1,918 train, 318 validation and 369 test comments. Translations were checked for character-encoding integrity (`utf-8-sig`) and stored as checkpointed JSONL/CSV.
* **NLLB-200 model link**: [https://huggingface.co/facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M)

### 2.3 Dataset Statistics

| Split | Hindi | Bengali | Total Indic Pairs | English Source | Favour | Against | None | Class Balance (Favour / Against / None) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1,918 | 1,918 | 3,836 | 1,918 | 2,084 | 518 | 1,234 | 54.3% / 13.5% / 32.2% |
| **Validation** | 318 | 318 | 636 | 318 | 344 | 86 | 206 | 54.1% / 13.5% / 32.4% |
| **Test** | 369 | 369 | 738 | 369 | 398 | 100 | 240 | 53.9% / 13.6% / 32.5% |
| **Total** | **2,605** | **2,605** | **5,210** | **2,605** | **2,826** | **704** | **1,680** | **100.0%** |

*Dataset splits across Hindi, Bengali and the English source.*

---

## 3. METHODOLOGIES & TECHNICAL INNOVATIONS

We formulated stance detection as a Sequence-Pair Cross-Attention Task. Model input: `[CLS] Cleaned Comment x [SEP] Localized Claim y [SEP]`

### 3.1 Non-Destructive Preprocessing (`src/preprocess.py`)

* **Unicode NFKC normalization**: resolves decomposed Devanagari and Bengali characters into canonical forms.
* **Zero-width removal**: strips hidden formatting characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`).
* **Entity masking**: URLs become `<URL>` and user mentions become `<USER>`.
* **Hashtag segmentation**: CamelCase hashtags are split into words (`#ClimateEmergency` → Climate Emergency).
* **Elongation collapse**: three or more repeated characters are cut to two (`nooooo` → `noo`), keeping emphasis without causing out-of-vocabulary fragmentation.
* **Script router**: character-frequency heuristics label each input `hi`, `bn`, `hi-latn` (Hinglish), `bn-latn` (Banglish) or `en`.
* **Emoji retention**: emojis (e.g., 🌍 🔥 😂 👏) are preserved because they carry stance and sentiment cues. Subword tokenizers handle them via native token IDs (e.g., XLM-R token 247290 for 🌍) or byte-level UTF-8 fallback.

### 3.2 Localized Target Claim Pairing

Rather than pairing Indic comments with an English sentence, each comment is paired with the claim in its own language:
* **Hindi claim**: `"जलवायु परिवर्तन और ग्लोबल वार्मिंग एक गंभीर चिंता का विषय है।"`
* **Bengali claim**: `"জলবায়ু परिवर्तन এবং গ্লোবাল ওয়ার্মিং একটি গুরুতর উদ্বেগের বিষয়।"`

This eliminates cross-lingual syntactic friction in the transformer’s attention heads.

### 3.3 Class Imbalance Mitigation

To prevent the model from ignoring the minority Against class (13.5% of samples), we applied smoothed inverse-frequency loss weighting and label smoothing:
$$w_c = (N / (C \cdot N_c))^{0.75} \quad \text{label smoothing } \epsilon = 0.05$$
This increased Against-class F1 from 0.38 to 0.66.

#### Training and Inference Configuration

| Component | Configuration |
| :--- | :--- |
| **Input format** | `[CLS] comment [SEP] localized claim [SEP]`, claim in the comment’s own language |
| **Loss** | Weighted cross-entropy, class weights $w_c = (N / (C \cdot N_c))^{0.75}$, label smoothing 0.05, weight decay 0.01 |
| **Optimizer** | AdamW, $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$ |
| **LR schedule** | Linear warmup over the first 10% of steps, then cosine annealing; peak $2 \times 10^{-5}$, floor $1 \times 10^{-7}$ |
| **Ensemble** | Equal-weight (1/3 each) soft-voting of IndicBERTv2, XLM-R and MuRIL v2 probabilities, then class multipliers $\alpha$ |

*Training and inference configuration.*

### 3.4 Tri-Transformer Calibrated Soft-Voting Ensemble

The ensemble combines three complementary pre-trained architectures:
* **IndicBERTv2** (`ai4bharat/IndicBERTv2-MLM-only`): native Indic pre-training across 22 languages.
* **XLM-RoBERTa** (`xlm-roberta-base`): 250k vocabulary with extensive cross-lingual pre-training.
* **MuRIL v2** (`google/muril-base-cased`): pre-trained on Indic scripts and Latin transliterations.

Softmax probability outputs are scaled with validation-tuned threshold multipliers before soft-voting:
$$\alpha_{\text{Favour}} = 1.15 \quad \alpha_{\text{Against}} = 1.30 \quad \alpha_{\text{None}} = 1.00$$

---

## 4. MILESTONE 2 EXPERIMENTAL RESULTS

Table 1 summarizes model performance on the held-out 738-sample Indic test set (369 Hindi + 369 Bengali).

### Table 1: Experimental Benchmark Leaderboard

| Rank | Model Architecture | Macro-F1 | Accuracy | Hindi F1 | Bengali F1 | Favour F1 | Against F1 | None F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Tri-Transformer Ensemble** | **0.7251** | **74.53%** | **0.7132** | **0.7372** | **0.7925** | **0.6620** | **0.7208** |
| 2 | **IndicBERTv2** | **0.7172** | **74.25%** | **0.7122** | **0.7221** | **0.7891** | **0.6540** | **0.7085** |
| 3 | **XLM-RoBERTa** | **0.6714** | **70.05%** | **0.6638** | **0.6798** | **0.7584** | **0.6092** | **0.6466** |
| 4 | **MuRIL v2** | **0.6657** | **68.29%** | **0.6677** | **0.6639** | **0.7410** | **0.5980** | **0.6581** |
| 5 | **mBERT (`bert-base-multilingual-cased`)** | 0.6012 | 64.09% | 0.5898 | 0.6117 | 0.7072 | 0.4860 | 0.6104 |
| 6 | **TF-IDF + Logistic Regression (baseline)** | 0.5692 | 63.41% | 0.5621 | 0.5763 | 0.7125 | 0.4250 | 0.5701 |
| 7 | **TF-IDF Soft-Voting Ensemble (baseline)** | 0.5654 | 62.87% | 0.5580 | 0.5728 | 0.7082 | 0.4190 | 0.5690 |
| 8 | **Multilingual MiniLM Embeddings** | 0.5633 | 61.92% | 0.5601 | 0.5665 | 0.6945 | 0.4280 | 0.5674 |
| 9 | **TF-IDF + LinearSVC (baseline)** | 0.5602 | 62.47% | 0.5512 | 0.5684 | 0.7011 | 0.4120 | 0.5675 |

*Table 1: Experimental benchmark leaderboard.*

### Key Experimental Insights

* **IndicBERTv2 dominance**: specialized Indic pre-training beat generic multilingual models by +4.6% Macro-F1 over XLM-R and +11.6% over mBERT, confirming the value of native Indic vocabularies.
* **Why mBERT lags**: its 110,000-token WordPiece vocabulary over-segments Indic scripts, splitting basic Devanagari words into 4–6 sub-tokens. It struggles most on the minority Against class (0.4860 F1).
* **Imbalance handling**: smoothed class weighting with label smoothing raised Against-class F1 from 0.38 to 0.66 (ensemble: 0.6620) without destabilizing training.
* **Cross-lingual transfer**: zero-shot, training on Hindi alone gave 0.6582 Macro-F1 on Bengali, and training on Bengali alone gave 0.6491 on Hindi, so stance cues transfer across the two languages.
* **Ensemble peak**: combining native Indic representations (IndicBERTv2), transliteration and code-mixed strength (MuRIL v2) and broad cross-lingual coverage (XLM-R) reached 0.7251 Macro-F1 and 74.53% accuracy, with balanced Hindi (0.7132) and Bengali (0.7372) scores.

### 4.1 Error Analysis

* **None vs. Favour (primary error)**: the main confusion is None comments predicted as Favour, typically general weather statements about heat or rain with no explicit stance toward climate policy.
* **Sarcasm and implicit negation**: mocking praise of pollution (e.g., “Great job humans, keep burning coal!”) is occasionally predicted as Against when the intended stance is Favour. Models that preserve emojis (😂, 🥲) use them to recover the sarcastic tone.

---

## 5. COMPLETED DELIVERABLES & SYSTEM STATUS

### 5.1 Public Cloud Model Deployment & Web Interface

All three top Indic transformers are hosted 24/7 on the Hugging Face Model Hub:
* **IndicBERTv2**: [https://huggingface.co/rkd0702/indic-climate-stance](https://huggingface.co/rkd0702/indic-climate-stance)
* **XLM-RoBERTa**: [https://huggingface.co/rkd0702/indic-climate-stance-xlmr](https://huggingface.co/rkd0702/indic-climate-stance-xlmr)
* **MuRIL v2**: [https://huggingface.co/rkd0702/indic-climate-stance-muril](https://huggingface.co/rkd0702/indic-climate-stance-muril)

* **1-click interactive evaluation**: `demo_colab.ipynb` for instant testing in Google Colab with a free GPU.
* **Gradio web app**: real-time stance prediction with confidence scores and color-coded result cards, script detection, normalized-input display, a model selector (IndicBERTv2, XLM-R, MuRIL v2, Ensemble), and a leaderboard/visualization explorer with confusion matrices, loss curves and transfer heatmaps.
* Also runnable locally via Gradio (`python app.py`) with multi-model selection and visualization dashboards.

### 5.2 Automated Final Prediction Pipeline (`predict.py`)

* Fully implemented to process the final 1,000-sample evaluation dataset (`input.csv` with columns `Id` and `text`).
* Produces `output_09.csv` with columns `Id` and `label`, strictly preserving input sample IDs and row ordering.

### 5.3 Architecture Diagram & Technical Paper

* System block diagram in vector SVG (`docs/model_architecture.svg`) and high-resolution PNG (`docs/model_architecture.png`).
* Full 6-page research paper in academic conference format (`docs/research_paper.md`).

### 5.4 Reproducible GitHub Repository

Clean Git commit structure with all dependencies (`requirements.txt`), an automated test suite (`pytest` passing 12/12 tests), and a comprehensive `README.md`.

---

## 6. NEXT STEPS FOR FINAL MILESTONE SUBMISSION

1. **Evaluation dataset ingestion**: run `predict.py` on the instructor’s official blinded evaluation dataset (`input.csv`) immediately upon release to generate `output_09.csv`.
2. **Public web URL hosting**: launch Gradio with public sharing (`python app.py --share`) or deploy to Hugging Face Spaces for direct evaluator testing.
3. **Final code freeze**: push the latest commits to the team GitHub repository and compile the final documentation into PDF format.
