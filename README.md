# Bank Term Deposit Subscription Prediction

This project implements a machine learning pipeline to predict whether a bank client will subscribe to a term deposit. It uses the [Bank Marketing Data Set](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing) (often accessed via `mstz/bank` on Hugging Face).

The model leverages a **Random Forest Classifier** and utilizes **SMOTE** (Synthetic Minority Over-sampling Technique) to address class imbalance, as subscription events are typically rare compared to non-subscriptions.

## 📊 Overview

The goal is to answer the question: **"Will this client subscribe to a term deposit?"**

The workflow includes:
-   **Data Loading:** Fetching the dataset using the `datasets` library.
-   **Preprocessing:** Cleaning data and removing duplicates.
-   **Feature Engineering:** One-Hot Encoding categorical variables (e.g., job, education) and preprocessing numerical features.
-   **Class Imbalance Handling:** Using SMOTE to create synthetic examples of the positive class (Subscribers).
-   **Model Training:** Training a Random Forest Classifier.
-   **Evaluation:** Assessing performance using Precision, Recall, F1-Score, and ROC-AUC.

## 🛠️ Requirements

-   `datasets`
-   `pandas`
-   `numpy`
-   `scikit-learn`
-   `imbalanced-learn`
-   `matplotlib` (for visualization in notebooks)
-   `seaborn` (for visualization in notebooks)

## 🚀 Usage

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/lmudu2/BankChurnPrediction.git
    cd BankChurnPrediction
    ```
    *(Note: Repository name might be legacy, but the project is about Subscription Prediction)*

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Prediction Script:**
    ```bash
    python subscription_prediction.py
    ```

## 📈 Results

The script outputs the Classification Report and Confusion Matrix, helping to quantify how well the model identifies potential subscribers vs. non-subscribers.
