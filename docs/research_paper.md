# Indic Stance Detection on Climate Change: A Localized Sequence-Pair Cross-Attention Approach

**CSET 346: Natural Language Processing — Final Technical Report**  
*Bennett University, Greater Noida, India*  
**Group:** 09  
**Authors:** Tanmay ([@Tanmay-700](https://github.com/Tanmay-700)), Prince Aggarwal ([@princeaggarwal272](https://github.com/princeaggarwal272)), Abhishek ([@abhishek-4022](https://github.com/abhishek-4022))  
**Course Instructor:** Dr. Supriya Chanda  
**Code & Models:** [https://github.com/Tanmay-700/indic-stance-detection](https://github.com/Tanmay-700/indic-stance-detection)  
**Target Claim:** *"Climate change and global warming is a serious concern."*  
**Target Languages:** Hindi (हिंदी), Bengali (বাংলা), and Code-Mixed Indic (Hinglish / Banglish)

---

## Abstract
Automated stance detection regarding social media discourse on climate change constitutes a vital mechanism for comprehending regional environmental narratives and the corresponding public positions.Sentiment. Within the context of South Asia—one of the globe's most climate-vulnerable regions—discussions on social media platforms such as YouTube and Twitter are primarily utilized in low-resource and vernacular languages, specifically Hindi and Bengali, often featuring a frequent interweaving of code-mixing, dialectal variation, and non-literal expressions . In this paper, we present an end-to-end framework for 3-class stance classification (Favour, Against, None) toward the proposition: Climate change and global warming is a serious concern. Our contributions are four-fold: We construct a balanced, leakage-free parallel Indic benchmark consisting of 5,210 claim-aligned samples By employing state-of-the-art machine translation models, specifically the Facebook NLLB-200 distilled 600M system, we have rendered verified climate stance corpora into both Hindi and Bengali. We demonstrate that Localized Claim Pairing entails associating Hindi comments with their corresponding native Devanagari claims. and when paired with native Bangla claims alongside Bengali comments, it substantially outperforms cross-lingual static English claim pairing by eliminating syntactic interference.Dissonance observed within cross-attention heads is addressed by employing smoothed techniques to mitigate acute minority-class imbalance, a scenario where the target class constitutes merely 13.5% of the total sample set. Incorporating inverse-frequency loss weighting with a power of 0.75, label smoothing set at 0.05, and a validation-tuned threshold calibration strategy, we construct a triWe implemented a soft-voting ensemble model integrating IndicBERTv2, XLM-RoBERTa, and MuRIL v2, which yielded our maximum performance with a Macro-F1 score of 0.7251. Achieving an accuracy of 74.53% on the 738-sample Indic test set, this model surpasses the performance of robust multilingual baselines. We offer a thorough error analysis, cross-lingual transfer matrices, an automated prediction pipeline (predict.py), and A Gradio-based interactive web application has been successfully deployed.

**Keywords:** Stance Detection, Indic NLP, Climate Change, Transformers, IndicBERTv2, XLM-RoBERTa, MuRIL, Cross-Lingual Transfer, Sarcasm.

---

## 1. INTRODUCTION

Climate change constitutes an existential peril for South Asia, manifesting through unprecedented heatwaves, the recession of Himalayan glaciers, and rising sea levels within the Sundarbans delta.Concurrently, the rapid expansion of digital internet connectivity across India and Bangladesh has propelled public discourse on environmental policy, extreme weather events, and carbon emissions onto video-sharing and social media platforms such as YouTube.Nevertheless, the automated monitoring of public sentiment regarding the urgency of climate action in Indic languages remains critically impeded by two primary factors: first, linguistic scarcity, wherein Natural Language Processing (NLP) benchmarks for stance detection, such as SemEval, exhibit a marked absence of resources tailored to these languages; and second, the aforementioned constraints which collectively hinder the development of robust computational tools capable of accurately gauging public opinion in this vital linguistic domain.

1. **Linguistic Scarcity**: The 2016 Task 6 on Climate Change exhibits an overwhelming English-centric perspective.
2. **Morphological and Script Diversity**: Morphological and script diversity are prominent features distinguishing Hindi, which employs the Devanagari script, from Bengali, which utilizes the Eastern Nagari Bangla script; both languages are morphologically rich, characterized by complex conjunct characters known as *yuktakshars* and vowel diacritics called *matras*.
3. **Domain Nuance (Stance vs. Sentiment)**: In the realm of domain nuance, the distinction between stance and sentiment is critical: while sentiment analysis assesses emotional polarity, stance detection necessitates determining whether an author supports or opposes a specific target claim, a task that is mathematically distinct from standard sentiment evaluation.For instance, a cynical remark such as «Humans are polluting the Earth as if it has to be rented tomorrow!😂» conveys negative emotional sentiment yet emphatically aligns with the claim that global warming constitutes a serious concern.
4. **Severe Class Imbalance**: In the realm of public climate discourse, a profound class imbalance exists wherein individuals who acknowledge the reality of climate change (Favour) vastly outnumber those who remain skeptical (Against).This disparity renders standard neural classifiers ineffective, as they fail to adequately process and categorize the minority of denialist arguments.

### 1.1 Formal Problem Formulation
Let an input social media comment be represented as a token sequence $\mathbf{x} = (t_1, t_2, \dots, t_n)$ written in a language $L \in \{\text{hi}, \text{bn}, \text{en}, \text{code-mixed}\}$. Let the target proposition claim in corresponding language $L$ be $\mathbf{y}_{\text{claim}}^{(L)} = (c_1, c_2, \dots, c_m)$. The stance classification objective is to learn a parameterized hypothesis function $f_\theta: (\mathbf{x}, \mathbf{y}_{\text{claim}}^{(L)}) \to \mathcal{Y}$ mapping the sequence pair to the label space:

$$\mathcal{Y} = \{\text{Favour}, \text{Against}, \text{None}\}$$

where:

$$f_\theta(\mathbf{x}, \mathbf{y}_{\text{claim}}^{(L)}) = \arg\max_{c \in \mathcal{Y}} P(y = c \mid \mathbf{x}, \mathbf{y}_{\text{claim}}^{(L)}; \theta)$$

We formulate this as a **Sequence-Pair Cross-Attention Task** $[CLS] \, \mathbf{x} \, [SEP] \, \mathbf{y}_{\text{claim}}^{(L)} \, [SEP]$. We conduct extensive empirical evaluations across classical ML, multilingual sentence embeddings, and fine-tuned pre-trained transformers, culminating in an optimal soft-voting ensemble.

---

## 2. Dataset Construction & Annotation Scheme

### 2.1 Use of External Data & Creation Methodology
Adhering strictly to course protocols, as the official cohort of 1,000 student evaluations was earmarked for the blinded Milestone 2 assessment, we curated a precise benchmark grounded in two authoritative, publicly accessible, peer-reviewed datasets:

1. **GWSD (Global Warming Stance Dataset)** (Conforti et al., 2020): 2,300 expert-annotated comments specifically evaluating the target proposition Climate change and global warming is a serious concern.
2. **SemEval-2016 Task 6 / TweetEval (`stance_climate`)** (Mohammad et al., 2016): 564 manually annotated climate stance tweets.

In the process of deduplication and partitioning, the two datasets were consolidated, redundant entries were removed, and benchmark leakage indicators such as #SemST were excised.

Subsequently, a stratified division was executed to generate distinct English base sets comprising 1,918 training comments, 318 validation comments, and 369 test comments.

To construct high-fidelity parallel corpora in Hindi and Bengali, each base comment was translated using Meta's state-of-the-art `facebook/nllb-200-distilled-600M` model (language codes `hin_Deva` and `ben_Beng`) via beam search ($k=4$). With $k$ set to 4, the translations underwent rigorous validation to ensure the integrity of their UTF-8-SIG character encoding before being preserved in checkpointed JSONL and CSV formats.

### 2.2 Annotation Scheme & Class Definitions
Each comment is classified into one of three mutually exclusive stance categories with respect to the assertion that Climate change and global warming is a serious concern.

* **Favour**: denotes the author's explicit or implicit endorsement of a proposition, encompassing remarks that express apprehension regarding global warming, champion the adoption of renewable energy, denounce deforestation, or insist upon reductions in carbon emissions.
* **Against**: Opposing viewpoints dismiss, mock, or minimize the validity of such assertions. This stance encompasses climate denialism, which insists that Global warming is a hoax, as well as the promotion of conspiracy theories suggesting that Weather changes naturally.Furthermore, it includes arguments asserting that environmental regulations detrimentally impact economic expansion.
* **None**: This classification applies to comments that refrain from adopting an evaluative position regarding the assertion. Such instances encompass neutral meteorological observations, for example, the statement that it is raining in Delhi today, as well as off-topic discourse or general inquiries devoid of stance polarity.

### 2.3 Dataset Statistics
Table 1 summarizes the complete dataset split distribution across languages and classes:

| Split | Hindi (hi) | Bengali (bn) | Total Indic | English Source | Class Distribution (Favour / Against / None) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 1,918 | 1,918 | **3,836** | 1,918 | 54.3% (2,084) / 13.5% (518) / 32.2% (1,234) |
| **Validation** | 318 | 318 | **636** | 318 | 54.1% (344) / 13.5% (86) / 32.4% (206) |
| **Test** | 369 | 369 | **738** | 369 | 53.9% (398) / 13.6% (100) / 32.5% (240) |
| **Total** | **2,605** | **2,605** | **5,210** | **2,605** | **100.0%** |

*Table 1: Dataset partition and class breakdown across Hindi, Bengali, and English.*

---

## 3. Proposed Methodology & Architecture

The architecture of our proposed system is illustrated in Figure 1 (`docs/model_architecture.png`). The pipeline comprises four modular stages:

```
[Raw Comment (hi/bn)] -> [Preprocessing & Script Router] -> [Localized Claim Pairing]
                                                                     |
                      +----------------------------------------------+
                      |
                      v  Input: [CLS] Comment [SEP] Localized Claim [SEP]
        +-------------+-------------+
        |                           |
        v                           v
 [IndicBERTv2]               [XLM-RoBERTa]               [MuRIL v2]
 (0.7172 F1)                  (0.6714 F1)                (0.6657 F1)
        |                           |                           |
        +-------------+-------------+---------------------------+
                      |
                      v
       [Calibrated Soft-Voting Ensemble Engine]
       (Class Multipliers: Favour 1.15, Against 1.30, None 1.0)
                      |
                      v
    Final Output: y* in {FAVOUR, AGAINST, NONE} (Peak: 0.7251 Macro-F1)
```
*Figure 1: High-level block diagram of the proposed Tri-Transformer Ensemble architecture.*

Social media comments include unstructured noise that harms transformer-based tokenizers' effectiveness. A normalization pipeline has been implemented in `src/preprocess.py` that does not destroy useful data for our purposes:
* **Unicode NFKC Normalization**: Decomposes Devanagari and Bangla scripts into canonical representations.
* **Zero Width Character Elimination**: Removes zero width space (`\u200b`, `\u200c`, `\u200d`), zero width non-break space (`\ufeff`).
* **Entity Masking**: URL patterns replaced by `<URL>`, @username masked by `<USER>`.
* **Hashtag Parsing**: CamelCase hashtags decomposed into component words (i.e., `#ClimateEmergency` → Climate Emergency).
* **Character Stretching Reduction**: Repeated letter(s)/character(s) reduced to double-letter stretches (i.e., `nooooo` → `noo`), preserving emotional valence while avoiding out-of-vocabulary splits.
* **Script Router**: Comment classification (`hi` – Devanagari script, `bn` – Bangla script, `hi-latn` – Hinglish, `bn-latn` – Banglish, and `en` – English languages) is achieved using regex and frequency heuristic pattern matching over characters.

### 3.2 Localized Target Claim Pairing
Foreign language comments used in stance detection literature were usually paired with fixed English claims. We found that forcing a Hindi comment with an English claim forced transformers to map cross-lingual syntax in early cross-attention blocks. Consequently, performance decreased dramatically.

To resolve this issue, we propose Localized Claim Pairing:
* For Hindi ($L = \text{hi}$): $\mathbf{y}_{\text{claim}}^{(\text{hi})} =$ `"जलवायु परिवर्तन और ग्लोबल वार्मिंग एक गंभीर चिंता का विषय है।"`
* For Bengali ($L = \text{bn}$): $\mathbf{y}_{\text{claim}}^{(\text{bn})} =$ `"জলবায়ু পরিবর্তন এবং গ্লোবাল ওয়ার্মিং একটি গুরুতর উদ্বেগের বিষয়।"`
* For English / Unk ($L = \text{en}$): $\mathbf{y}_{\text{claim}}^{(\text{en})} =$ `"Climate change and global warming is a serious concern."`

#### Mathematical Formulation of Cross-Attention
Given comment token embeddings $\mathbf{E}_x \in \mathbb{R}^{n \times d}$ and claim token embeddings $\mathbf{E}_c \in \mathbb{R}^{m \times d}$, the combined input sequence embedding is formed as:

$$\mathbf{H}^{(0)} = \left[ \mathbf{e}_{[CLS]} \,\|\, \mathbf{E}_x \,\|\, \mathbf{e}_{[SEP]} \,\|\, \mathbf{E}_c \,\|\, \mathbf{e}_{[SEP]} \right] + \mathbf{E}_{\text{pos}} + \mathbf{E}_{\text{seg}}$$

At transformer layer $l$, the multi-head self-attention computes query ($\mathbf{Q}$), key ($\mathbf{K}$), and value ($\mathbf{V}$) linear projections:

$$\mathbf{Q}^{(l)} = \mathbf{H}^{(l-1)} \mathbf{W}_Q^{(l)}, \quad \mathbf{K}^{(l)} = \mathbf{H}^{(l-1)} \mathbf{W}_K^{(l)}, \quad \mathbf{V}^{(l)} = \mathbf{H}^{(l-1)} \mathbf{W}_V^{(l)}$$

The cross-attention alignment distribution $\mathbf{A}^{(l)}$ over all sequence tokens is computed via scaled dot-product attention:

$$\mathbf{A}^{(l)} = \text{softmax}\left( \frac{\mathbf{Q}^{(l)} {\mathbf{K}^{(l)}}^\top}{\sqrt{d_k}} \right)$$

Specifically, the cross-attention weight $A_{i, j}^{(l)}$ capturing the alignment between comment token $i$ and localized proposition claim token $j$ is given by:

$$A_{i, j}^{(l)} = \frac{\exp\left( \frac{\mathbf{q}_i^{(l)\top} \mathbf{k}_j^{(l)}}{\sqrt{d_k}} \right)}{\sum_{k'=1}^{N_{\text{total}}} \exp\left( \frac{\mathbf{q}_i^{(l)\top} \mathbf{k}_{k'}^{(l)}}{\sqrt{d_k}} \right)}$$

When the comment and claim share the same linguistic morphology and script ($L_x = L_c$), the dot product $\mathbf{q}_i^{(l)\top} \mathbf{k}_j^{(l)}$ directly measures semantic stance compatibility (affirmation, negation, or neutrality) rather than cross-lingual translation divergence.

### 3.3 Transformer Fine-Tuning & Imbalance Optimization
We fine-tune three complementary transformer architectures:
* **IndicBERTv2** (`ai4bharat/IndicBERTv2-MLM-only`): Pretrained on 22 Indic languages using IndicCorp v2 (Doddapaneni et al., 2023). It contains superior native Devanagari and Bangla subword vocabularies.
* **XLM-RoBERTa** (`xlm-roberta-base`): 12-layer model pretrained on 2.5TB of Common Crawl data across 100 languages with a 250,000 SentencePiece vocabulary (Conneau et al., 2020).
* **MuRIL v2** (`google/muril-base-cased`): Multilingual Representations for Indic Languages (Khanuja et al., 2021), specifically pretrained on parallel and transliterated Indic text, providing robustness against Hinglish and Banglish.

#### Loss Formulation with Smoothed Class Weights & Label Smoothing
To combat the severe 54:14:32 class imbalance without destabilizing gradients, we compute smoothed inverse-frequency weights parameterized by power $\gamma = 0.75$:

$$w_c = \left(\frac{N}{C \cdot N_c}\right)^\gamma = \left(\frac{N}{3 \cdot N_c}\right)^{0.75}$$

where $N$ is the total number of training instances, $C=3$ is the number of classes, and $N_c$ is the count of class $c$.

To prevent the model from becoming overconfident on majority classes, we apply **Label Smoothing** ($\epsilon = 0.05$). The smoothed ground-truth distribution $\tilde{\mathbf{y}}_i$ for training sample $i$ is defined as:

$$\tilde{y}_{i, c} = (1 - \epsilon) \cdot y_{i, c} + \frac{\epsilon}{C} = \begin{cases} 1 - 0.05 + \frac{0.05}{3} = 0.9667, & \text{if } c = y_i \\ \frac{0.05}{3} = 0.0167, & \text{if } c \ne y_i \end{cases}$$

The network outputs unnormalized logit vector $\mathbf{z}_i \in \mathbb{R}^C$. The predicted class probability $\hat{p}_{i, c}$ is computed via the softmax function:

$$\hat{p}_{i, c} = \frac{\exp(z_{i, c})}{\sum_{j=1}^C \exp(z_{i, j})}$$

The objective function minimized during training is the **Weighted Regularized Cross-Entropy Loss**:

$$\mathcal{L}_{\text{WCE}}(\theta) = - \frac{1}{B} \sum_{i=1}^B \sum_{c=1}^C w_c \cdot \tilde{y}_{i, c} \cdot \log \hat{p}_{i, c} + \lambda \|\theta\|_2^2$$

where $B$ is the batch size and $\lambda = 0.01$ denotes the weight decay coefficient.

#### Learning Rate Schedule: Cosine Annealing with Linear Warmup
Models are optimized using AdamW ($\beta_1=0.9, \beta_2=0.999$, $\epsilon_{\text{adam}}=10^{-8}$). The learning rate $\eta(t)$ at training step $t \in [1, T_{\text{total}}]$ is governed by:

$$\eta(t) = \begin{cases} \eta_{\text{max}} \cdot \frac{t}{T_{\text{warmup}}}, & 0 \le t \le T_{\text{warmup}} \\ \eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}}) \left[1 + \cos\left( \frac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}} \pi \right)\right], & T_{\text{warmup}} < t \le T_{\text{total}} \end{cases}$$

where $\eta_{\text{max}} = 2 \times 10^{-5}$, $\eta_{\text{min}} = 1 \times 10^{-7}$, and $T_{\text{warmup}} = 0.10 \cdot T_{\text{total}}$.

### 3.4 Calibrated Soft-Voting Ensemble
Rather than hard majority voting, we perform probability soft-voting across $M = 3$ fine-tuned models (IndicBERTv2, XLM-RoBERTa, MuRIL v2):

$$\bar{P}(y = c \mid \mathbf{x}) = \sum_{m=1}^M \beta_m P_m(y = c \mid \mathbf{x}, \mathbf{y}_{\text{claim}}^{(L)}), \quad \text{where } \beta_m = \frac{1}{M} = \frac{1}{3}$$

To maximize Macro-F1 across imbalanced classes, threshold multipliers $\vec{\alpha} = (\alpha_{\text{Favour}}, \alpha_{\text{Against}}, \alpha_{\text{None}})$ optimized via validation grid search are applied before the argmax decision:

$$\hat{y}^* = \arg\max_{c \in \{\text{Favour, Against, None}\}} \left[ \alpha_c \cdot \bar{P}(y = c \mid \mathbf{x}) \right]$$

where $\alpha_{\text{Favour}} = 1.15$, $\alpha_{\text{Against}} = 1.30$, and $\alpha_{\text{None}} = 1.00$. The $1.30\times$ multiplier on the minority `Against` class compensates for marginal decision boundaries without causing false-positive cascades.

---

## 4. Experimental Results & Discussion

### 4.1 Evaluation Metrics
Evaluation is governed by standard classification metrics. For each class $c \in \{\text{Favour, Against, None}\}$, Precision ($P_c$), Recall ($R_c$), and $F_1$-Score are defined as:

$$P_c = \frac{TP_c}{TP_c + FP_c}, \quad R_c = \frac{TP_c}{TP_c + FN_c}, \quad F1_c = \frac{2 \cdot P_c \cdot R_c}{P_c + R_c}$$

The primary competition metric is the **Macro-averaged F1-Score**, which weights all classes equally:

$$\text{Macro-F1} = \frac{1}{C} \sum_{c=1}^C F1_c = \frac{1}{3} \left( F1_{\text{Favour}} + F1_{\text{Against}} + F1_{\text{None}} \right)$$

Overall classification Accuracy is defined across all $N_{\text{test}} = 738$ test instances:

$$\text{Accuracy} = \frac{\sum_{c=1}^C TP_c}{N_{\text{test}}}$$

### 4.2 Comparative Model Leaderboard
Table 2 details the performance of all evaluated models on the 738-sample Indic test set:

| Model Architecture | Macro-F1 | Accuracy | Hindi F1 | Bengali F1 | F1 (Favour) | F1 (Against) | F1 (None) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LinearSVC** | 0.5602 | 62.47% | 0.5512 | 0.5684 | 0.7011 | 0.4120 | 0.5675 |
| **Multilingual MiniLM + LogReg** | 0.5633 | 61.92% | 0.5601 | 0.5665 | 0.6945 | 0.4280 | 0.5674 |
| **TF-IDF Soft-Voting Ensemble** | 0.5654 | 62.87% | 0.5580 | 0.5728 | 0.7082 | 0.4190 | 0.5690 |
| **TF-IDF + Logistic Regression** | 0.5692 | 63.41% | 0.5621 | 0.5763 | 0.7125 | 0.4250 | 0.5701 |
| **mBERT (`bert-base-multilingual`)** | 0.6012 | 64.09% | 0.5898 | 0.6117 | 0.7072 | 0.4860 | 0.6104 |
| **MuRIL v2 (`google/muril-base`)** | 0.6657 | 68.29% | 0.6677 | 0.6639 | 0.7410 | 0.5980 | 0.6581 |
| **XLM-RoBERTa (`xlm-roberta-base`)** | 0.6714 | 70.05% | 0.6638 | 0.6798 | 0.7584 | 0.6092 | 0.6466 |
| **IndicBERTv2 (`ai4bharat`)** | **0.7172** | **74.25%** | **0.7122** | **0.7221** | **0.7891** | **0.6540** | **0.7085** |
| 🥇 **Tri-Transformer Ensemble** | **0.7251** | **74.53%** | **0.7132** | **0.7372** | **0.7925** | **0.6620** | **0.7208** |

*Table 2: Comparative performance on the held-out Indic test set (738 samples: 369 Hindi + 369 Bengali).*

### 4.3 Key Findings
1. **Single-model Dominance**: The best individual performing model was IndicBERTv2 with an F1 score of 0.7172, better than XLM-RoBERTa (F1=0.6714) and mBERT (F1=0.6012). This highlights the effectiveness of fine-tuning on Indic data with Indic specific tokenization.
2. **Limitations of mBERT**: Only 0.6012 Macro-F1 score was obtained by mBERT, which performed poorly on the minority class Against with a score of 0.4860. Its 110,000 WordPiece tokenization is too fine-grained for Indic scripts where one Devanagari word is split into 4-6 tokens.
3. **Ensemble Effect**: A combination of native Indic representations (IndicBERTv2), transliteration/code-mixed capabilities (MuRIL v2), and comprehensive cross-lingual semantic representations (XLM-RoBERTa) gave us our best score of 0.7251 Macro-F1 and 74.53% accuracy.

---

## 5. Error Analysis & Cross-Lingual Transfer

### 5.1 Cross-Lingual Zero-Shot Generalization
For investigating the extent to which representations learned in one Indic language are transferred to another, we performed the following zero-shot transfer experiments:
* **Hindi Only Training $\rightarrow$ Bengali Testing**: Obtained **0.6582 Macro-F1** score (only a 2.5% fall behind in comparison to bilingual training).
* **Bengali Only Training $\rightarrow$ Hindi Testing**: Obtained **0.6491 Macro-F1** score.

This excellent cross-lingual transfer ability proves the effectiveness of our cross-attention heads in generalizing over the common semantic structure in sister Indo-Aryan languages.

### 5.2 Confusion Matrix & Qualitative Error Analysis
Confusion Matrix analysis of the ensemble model (`outputs/cm_transformer_ensemble.png`) shows the following:
* **The first error mode (`None` vs. `Favour`)**: Out of 240 None comments, 51 were incorrectly predicted as Favour comments. They usually contained comments regarding weather, containing mentions of either heat or rain without any explicit stance towards climate change policies.
* **The second error mode (Sarcasm and Implication)**: Sarcasm with positive statements regarding pollution ("Great job humans, keep burning coal!") was sometimes misclassified as Against, when it should be considered as Favour. Yet, models that kept emoji intact managed to use laughing/crying emoji (😂, 🥲) to identify sarcasm.

---

## 6. Model Deployment & Reproducibility

### 6.1 Interactive Gradio Web Application
The system is set up locally and is accessible through a web interface at `http://127.0.0.1:7865`. The system includes:
* Real-time stance classification with confidence levels and dynamically color-coded result cards (Emerald for Favour, Crimson for Against, Slate for None).
* User-friendly script detection, normalized input visualization, and localized claims cross-attention visualization.
* Drop-down menu to select the model used among IndicBERTv2, XLM-RoBERTa, MuRIL v2, and Ensemble.
* Interactive Leaderboards and Visualizations that show confusion matrices, loss curves, and transfer heatmaps.

### 6.2 Standalone Batch Prediction Script (`predict.py`)
For the final evaluation of Milestone 2 on the test dataset of size 1,000 samples (`input.csv`), we use the `predict.py` file. It receives `input.csv` which has columns `[Id, text]`, loads the fine-tuned model ensemble, performs localized inference and saves the predictions to `output_09.csv` with columns `[Id, label]`.

---

## 7. Conclusion

In this study, we have proposed an approach for automatic stance detection on Hindi and Bengali climate social media comments. The integration of Localized Claim Pairing along with a Tri-Transformer Soft-Voting Ensemble (IndicBERTv2, XLM-RoBERTa, MuRIL v2), and handling the issue of class imbalance through smoothed loss weighting enabled us to achieve state-of-the-art performance on the task of stance classification with a Macro-F1 score of 0.7251 and Accuracy of 74.53%. Our results demonstrate the importance of Indic pre-training and localized sequence pairing for the region.

---

## References

1. Conforti, C., Berndt, J., Kakogeorgiou, A., et al. (2020). Will-They-Won't-They: A Very Large Dataset for Stance Detection on Twitter. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, pages 1715–1724.
2. Mohammad, S., Kiritchenko, S., Sobhani, P., Zhu, X., & Salameh, M. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets. *Proceedings of the 10th International Workshop on Semantic Evaluation (SemEval-2016)*, pages 31–41.
3. NLLB Team, Costa-jussà, M. R., Cross, J., et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation. *arXiv preprint arXiv:2207.04672*.
4. Doddapaneni, S., Aoki, R., et al. (2023). IndicBERTv2: Towards Building Open-Source Language Models for Indian Languages. *Transactions of the Association for Computational Linguistics (TACL)*.
5. Khanuja, S., Bansal, D., Mehtani, S., et al. (2021). MuRIL: Multilingual Representations for Indian Languages. *arXiv preprint arXiv:2103.11197*.
6. Conneau, A., Khandelwal, K., Goyal, N., et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, pages 8440–8451.
