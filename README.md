---
title: SentimentFlow
emoji: 🐦
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: "1.41.0"
app_file: app.py
pinned: false
---

# SentimentFlow: Twitter Sentiment Analysis for Apple & Google Products

## Overview

SentimentFlow is a Natural Language Processing (NLP) project that classifies the sentiment of tweets directed at Apple and Google products into three categories: **positive**, **negative**, and **neutral**. The insights derived help companies, marketing teams, and decision-makers understand public opinion and make informed strategic decisions.

A **live interactive demo** is included as a Streamlit app (`app.py`) that lets users type any tweet and get an instant sentiment prediction with confidence scores.

---

## Business Understanding

### Problem Statement
Accurately classify tweets related to Apple and Google products to help stakeholders:
- Identify and address negative sentiment promptly
- Reinforce strategies associated with positive sentiment
- Understand the neutral majority for balanced context

### Stakeholders
| Stakeholder | Use Case |
|---|---|
| Apple & Google | Monitor product perception, identify issues |
| Marketing Teams | Adjust campaigns, respond to feedback |
| Decision-Makers | Inform product development and brand management |

### Target
Accuracy and macro-averaged Recall ≥ 80%

---

## Dataset

| Property | Detail |
|---|---|
| **Source** | CrowdFlower via data.world |
| **File** | `data/judge-1377884607_tweet_product_company.csv` |
| **Size** | 9,093 tweets (8,909 after cleaning) |
| **Columns** | `tweet_text`, `emotion_in_tweet_is_directed_at`, `is_there_an_emotion_directed_at_a_brand_or_product` |
| **Products covered** | iPad, iPhone, Apple, Google, Android, and more |

### Class Distribution (after cleaning)

| Sentiment | Count | % |
|---|---|---|
| Neutral | 5,372 | 60.3% |
| Positive | 2,968 | 33.3% |
| Negative | 569 | 6.4% |

> The dataset is significantly imbalanced — negative tweets are a small minority.

---

## Project Structure

```
twitter-sentiment-analysis/
├── data/
│   ├── Apple-Twitter-Sentiment-DFE.csv              # Apple-only dataset (reference)
│   └── judge-1377884607_tweet_product_company.csv   # Main dataset (Apple + Google)
├── models/
│   └── distilbert/
│       ├── checkpoint-446/                          # End of epoch 1
│       ├── checkpoint-892/                          # End of epoch 2 ← best model (lowest val loss)
│       └── checkpoint-1338/                         # End of epoch 3
├── notebooks/
│   └── Alex.ipynb                                   # Main analysis notebook
├── app.py                                           # Streamlit demo app
├── environment.yml                                  # Conda environment specification
├── CLAUDE.md                                        # Project context for Claude Code
└── README.md
```

---

## Setup

### 1. Create and activate the conda environment

```bash
conda env create -f environment.yml
conda activate sentimentflow
```

### 2. Register the Jupyter kernel

```bash
python -m ipykernel install --user --name sentimentflow --display-name "Python (sentimentflow)"
```

### 3. Launch Jupyter

```bash
jupyter lab
```

Open `notebooks/Alex.ipynb` and select the **Python (sentimentflow)** kernel.

### 4. Run the Streamlit demo app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Methodology

### 1. Data Cleaning
- Renamed columns for readability
- Dropped ambiguous labels (`"I can't tell"`) and duplicate tweets
- Mapped sentiment labels: `Positive emotion` → `positive`, `Negative emotion` → `negative`, `No emotion toward brand or product` → `neutral`

### 2. Exploratory Data Analysis (EDA)
- Sentiment distribution (bar + pie charts)
- Top 10 products/brands mentioned
- Word frequency distributions per sentiment class (lemmatized, top 15)
- Bigram analysis per sentiment class (top 10 word pairs)
- Word clouds per sentiment class

### 3. Text Preprocessing
- Lowercasing, URL removal, mention stripping, punctuation removal
- Tokenization using NLTK
- Stop word removal
- Lemmatization using `WordNetLemmatizer`

### 4. Feature Engineering
- **TF-IDF Vectorizer** — unigrams + bigrams, 5,000 features (best performer)
- **CountVectorizer** — unigrams + bigrams, 5,000 features (baseline comparison)
- `class_weight='balanced'` applied to handle class imbalance without synthetic data

### 5. Models Trained

| Model | Vectorizer | Imbalance Handling |
|---|---|---|
| Logistic Regression | TF-IDF | `class_weight='balanced'` |
| Naive Bayes | CountVectorizer | — |
| Naive Bayes | TF-IDF | — |
| Random Forest | TF-IDF | `class_weight='balanced'` |
| Decision Tree | TF-IDF | `class_weight='balanced'` |

### 6. Hyperparameter Tuning
GridSearchCV (5-fold CV) on the two best baseline models:

- **Logistic Regression** — searched: `C`, `solver`, `max_iter`
- **Random Forest** — searched: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`

### 7. Deep Learning — DistilBERT Fine-Tuning
- Pre-trained `distilbert-base-uncased` from HuggingFace, fine-tuned for 3-class classification
- Custom `WeightedTrainer` applies class weights to `CrossEntropyLoss` to handle imbalance
- Tokenized with `DistilBertTokenizerFast` (`max_length=128`)
- Trained for **3 epochs on CPU** (~75 minutes)
- Best checkpoint: `models/distilbert/checkpoint-892` (epoch 2, lowest validation loss)

### 8. Streamlit Demo App
- Interactive UI built with Streamlit (`app.py`)
- Loads the fine-tuned DistilBERT checkpoint
- User inputs any tweet → returns sentiment prediction + confidence scores for all 3 classes
- Includes 5 pre-loaded example tweets for quick testing

---

## Results

### Baseline Models

| Model | Accuracy |
|---|---|
| NB + TF-IDF | 66.4% |
| RF + TF-IDF | 66.5% |
| LR + TF-IDF | 64.7% |
| NB + CountVec | 63.6% |
| DT + TF-IDF | 59.1% |

### Tuned Models (GridSearchCV)

| Model | Best Params | CV Accuracy | Test Accuracy |
|---|---|---|---|
| LR (Tuned) | `C=10, solver=lbfgs` | 65.3% | 64.6% |
| **RF (Tuned)** | `n_estimators=100, min_samples_split=5` | **67.3%** | **67.1%** |

### Deep Learning — DistilBERT (3 epochs, CPU)

**Training progression:**

| Epoch | Training Loss | Validation Loss | Accuracy |
|---|---|---|---|
| 1 | 0.877 | 0.904 | 59.9% |
| 2 | 0.695 | **0.814** ← best | 65.2% |
| 3 | 0.460 | 0.998 | 67.9% |

> Epoch 2 was selected as the best model (`load_best_model_at_end=True`) due to lowest validation loss. Epoch 3 shows overfitting (training loss drops but validation loss rises).

**Final comparison — DistilBERT (epoch 2) vs best classical model:**

| Metric | RF Tuned (best classical) | DistilBERT (best checkpoint) |
|---|---|---|
| Accuracy | 67.1% | 65.1% |
| Negative recall | 25% | **69%** |
| Positive recall | 48% | 64% |
| Neutral recall | 82% | 65% |

> **Most significant result:** Negative class recall jumped from 25% → 69% with DistilBERT.
> Context understanding ("not good" ≠ "good") directly addresses the hardest classification challenge.

### Key Observations
- **Negative class recall** improved dramatically with DistilBERT (25% → 69%) due to contextual language understanding
- **TF-IDF outperforms CountVectorizer** consistently across all classical models
- **`class_weight='balanced'`** keeps CV and test scores consistent — no inflated metrics from SMOTE
- Classical ML plateaus at ~67% due to loss of word context in bag-of-words representations

---

## Key Findings

1. **TF-IDF vectorization** with unigrams + bigrams provides the best feature representation for classical ML.
2. **`class_weight='balanced'`** is the most principled way to handle imbalance in text classification — SMOTE on sparse TF-IDF vectors inflates CV scores without improving real test performance.
3. The **negative class** (6.4% of data) is the primary bottleneck for classical ML — DistilBERT addresses this through contextual understanding.
4. **DistilBERT** is the best overall model — same overall accuracy as RF but **2.8× better negative recall** (69% vs 25%).

---

## Demo App

Run locally:
```bash
conda activate sentimentflow
streamlit run app.py
```

**Features:**
- Colour-coded sentiment result card (red / grey / green)
- Confidence score bars for all 3 classes
- 5 clickable example tweets
- Model info and training stats in sidebar

**Deployment options:**
- **HuggingFace Spaces** (recommended) — free hosting, built for ML demos, no file size limits for models uploaded to HuggingFace Hub
- **Streamlit Community Cloud** — free, requires Git LFS for large model files
- **Local demo** — record a screen video for portfolio/LinkedIn

---

## Recommendations

| Recommendation | Detail |
|---|---|
| Monitor Negative Sentiments | Implement real-time alerts for negative tweet spikes |
| Expand Data Collection | Collect more negative examples to address class imbalance at the source |
| Deep Learning ✅ Done | DistilBERT fine-tuned — negative recall improved from 25% → 69% |
| Streamlit Demo ✅ Done | Interactive app built and ready to run locally |
| Deploy to HuggingFace Spaces | Push model to HuggingFace Hub → deploy `app.py` as a public Space |
| Continuous Retraining | Retrain regularly as language and product landscapes evolve |

---

## Dependencies

See [environment.yml](environment.yml) for the full list. Key packages:

- `pandas`, `numpy` — data manipulation
- `scikit-learn` — ML models, vectorization, evaluation
- `nltk` — tokenization, lemmatization, stop words
- `wordcloud` — word cloud visualizations
- `matplotlib`, `seaborn` — plotting
- `imbalanced-learn` — SMOTE (used for comparison)
- `torch`, `transformers`, `accelerate`, `datasets` — DistilBERT fine-tuning
- `streamlit` — interactive demo app
- `jupyter`, `ipykernel` — notebook environment
