# Sentiment-Analysis-on-Food-Review-using-Machine-Learning-Approach

## Project Overview

This project performs sentiment analysis on food reviews using machine learning and deep learning methods. Given a text review, the objective is to classify the review as **positive** or **negative**. The work follows a complete ML workflow: Exploratory Data Analysis (EDA), data cleaning, text preprocessing, feature engineering, model building, evaluation, and visualization.

---

## Objective

Given a review text, predict the sentiment (positive or negative) using classical ML models and deep learning (LSTM). Compare multiple featurization approaches (Bag-of-Words, TF-IDF, Word2Vec) and many classifiers to identify which combinations work best for this dataset.

---

## Data Source

Amazon Fine Food Reviews dataset from Kaggle:
[https://www.kaggle.com/snap/amazon-fine-food-reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews)

**Dataset summary** (as provided):

* Number of reviews: 568,454
* Number of users: 256,059
* Number of products: 74,258
* Timespan: Oct 1999 - Oct 2012
* Columns: 10 (Id, ProductId, UserId, ProfileName, HelpfulnessNumerator, HelpfulnessDenominator, Score, Time, Summary, Text)

---

## Key Steps / Pipeline

1. **Exploratory Data Analysis (EDA)**

   * Inspect class distribution, review lengths, scores vs sentiment.
   * Visualizations: word clouds, histograms, distplots, TSNE for different featurizations.

2. **Data Cleaning & Preprocessing**

   * Remove duplicates and irrelevant columns.
   * Clean review text: remove HTML tags, punctuation, numbers, extra whitespace.
   * Tokenization, stopword removal, and stemming (PorterStemmer) or lemmatization.
   * Convert scores to binary sentiment label (e.g., score >=4 => positive, <=2 => negative; optionally remove neutral 3s).

3. **Text Featurization**

   * Bag-of-Words (unigrams)
   * TF-IDF
   * Average Word2Vec embeddings
   * TF-IDF weighted Word2Vec

4. **Modeling**

   * Classical ML models: K-Nearest Neighbors (brute & kd-tree), Naive Bayes (Bernoulli & Multinomial), Logistic Regression (with L1/L2 and hyperparameter search), SVM (RBF and linear, plus SGDClassifier), Decision Trees, Random Forest, Gradient Boosted Decision Trees (GBDT).
   * Deep learning: LSTM-based RNNs (single-layer and multi-layer architectures).

5. **Evaluation**

   * Metrics: Accuracy, Precision, Recall, F1-score, Confusion Matrix.
   * Visual checks: confusion matrices, feature importance word clouds, TSNE projections.

---

## Highlights / Findings (from experiments)

> These results are taken from the referenced experiments and summarize relative performance across featurizations and models.

* **KNN**

  * Very slow to train. Best accuracy achieved with Average Word2Vec featurization: **89.38%**.
  * kd-tree and brute-force gave similar results.

* **Naive Bayes**

  * Bernoulli NB outperformed Multinomial NB for this task.
  * Best F1 score achieved with BOW featurization: **0.9342**.

* **Logistic Regression**

  * TF-IDF featurization performed best.
  * Best reported results: **F1 = 0.967**, **Accuracy = 91.39%**.
  * Observed: increasing regularization strength (decreasing C) with L1 increases sparsity.

* **SVM**

  * BOW featurization with a linear kernel (with grid search) gave **F1 = 0.9201**.
  * SGDClassifier (linear model trained with stochastic gradient descent) trains much faster.

* **Decision Trees**

  * BOW with max_depth=8 gave **Accuracy = 85.8%**, **F1 = 0.858**.
  * Trees on high-dimensional BOW/tf-idf require careful depth limiting to avoid blowup.

* **Ensemble Methods (Random Forest & GBDT)**

  * Random Forest (TF-IDF) with base learners=10 (tuned by random search) gave **F1 = 0.857**.
  * GBDT (TF-IDF) with base learners ≈275 and depth=10 produced **F1 = 0.8708**.

* **LSTM (RNNs)**

  * Implemented single and multi-layer LSTM architectures.
  * Adding a second LSTM layer increased test accuracy but models were prone to overfitting.

---

## Folder / File Structure (suggested)

```
Sentiment-Analysis-on-Food-Review/
├─ data/
│  ├─ raw/                    # original downloaded dataset
│  └─ processed/              # cleaned and preprocessed files (train/test splits)
├─ notebooks/
│  ├─ 01_eda.ipynb
│  ├─ 02_preprocessing.ipynb
│  ├─ 03_feature_engineering.ipynb
│  ├─ 04_modeling_classical.ipynb
│  └─ 05_lstm.ipynb
├─ src/
│  ├─ data_processing.py
│  ├─ features.py
│  ├─ models.py
│  └─ utils.py
├─ models/                    # saved model binaries / checkpoints
├─ requirements.txt
├─ README.md
└─ LICENSE
```

---

## How to run (example)

1. Clone the repo and create a virtual environment:

```bash
git clone <your-repo-url>
cd Sentiment-Analysis-on-Food-Review
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
```

2. Place `Reviews.csv` (from Kaggle dataset) into `data/raw/`.

3. Run preprocessing and feature scripts (or open the notebooks):

```bash
python src/data_processing.py --input data/raw/Reviews.csv --output data/processed/
python src/features.py --input data/processed/ --method tfidf --output data/processed/tfidf.npz
```

4. Train a classical model (example using Logistic Regression with TF-IDF):

```bash
python src/models.py --model logistic_regression --features data/processed/tfidf.npz --save models/logreg_tfidf.pkl
```

5. Evaluate / visualize results using notebooks or `src/utils.py` evaluation functions.

---

## Requirements (example)

* Python 3.8+
* pandas
* numpy
* scikit-learn
* gensim
* matplotlib
* seaborn
* nltk
* tqdm
* tensorflow / keras or pytorch (for LSTM)

Create a `requirements.txt` using `pip freeze` after installing desired versions.

---

## References

* Amazon Fine Food Reviews dataset — Kaggle. ([https://www.kaggle.com/snap/amazon-fine-food-reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews))
* Project inspiration and experimental results taken from: *Amazon-Food-Reviews-Analysis-and-Modelling* (as provided by the user).

---

## Future Work & Improvements

* Experiment with more advanced pretrained embeddings (GloVe, FastText, or transformer-based encoders like BERT).
* Use data augmentation and class balancing techniques.
* Hyperparameter optimization with more exhaustive search (Bayesian optimization).
* Deploy the best model as a REST API for real-time sentiment prediction.

---

## Contact

For questions or collaboration: `your-email@example.com` (replace with your contact).

---

*README generated to capture the project steps, experiments and results for the `Sentiment-Analysis-on-Food-Review-using-Machine-Learning-Approach` project.*

