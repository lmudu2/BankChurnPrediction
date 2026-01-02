# Bank Customer Churn Prediction

This project implements a machine learning pipeline to predict bank customer churn. It utilizes a **Random Forest Classifier** and addresses class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique) to achieve high predictive accuracy.

## 📊 Overview

The goal of this analysis is to identify customers likely to leave the bank (churn) based on various features such as demographics, account information, and activity. The workflow includes comprehensive Exploratory Data Analysis (EDA), feature engineering, and rigorous model evaluation.

**Key Highlights:**
-   **Dataset:** `mstz/bank` (sourced via Hugging Face `datasets` library).
-   **Model:** Random Forest Classifier.
-   **Performance:** Achieved ~93% accuracy after applying SMOTE.

## 🛠️ Workflow

The notebook follows these key steps:

1.  **Data Loading & Cleaning:**
    -   Loaded data using the `datasets` library.
    -   Checked for and removed duplicate entries.
    -   Verified no null values were present.

2.  **Exploratory Data Analysis (EDA):**
    -   Univariate analysis of numerical and categorical variables.
    -   Correlation heatmap to identify feature relationships.
    -   Visualizations using Matplotlib and Seaborn.

3.  **Feature Engineering:**
    -   **Encoding:** One-Hot Encoding for nominal categorical variables.
    -   **Scaling:** Feature scaling applied to numerical columns (e.g., 'age').
    -   **outlier Handling:** Addressed skewness in data.

4.  **Model Training (Iteration 1):**
    -   Initial training with Random Forest.
    -   *Result:* Good accuracy (~88%) but potentially biased due to class imbalance.

5.  **Handling Class Imbalance:**
    -   Applied **SMOTE** to generate synthetic samples for the minority class (Churners).

6.  **Model Training (Iteration 2):**
    -   Retrained Random Forest on the balanced dataset.
    -   *Result:* Significant improvement in performance (~93%).

7.  **Evaluation:**
    -   Classification Report (Precision, Recall, F1-Score).
    -   Confusion Matrix.
    -   ROC (Receiver Operating Characteristic) and AUC (Area Under Curve) analysis.
    -   Feature Importance analysis.

## 📦 Requirements

To run this notebook, you need the following Python libraries:

```txt
datasets
pandas
numpy
matplotlib
seaborn
scikit-learn
imblearn
```

## 🚀 Usage

1.  **Open the Notebook:**
    You can run the analysis directly in [Google Colab](https://colab.research.google.com/drive/1tH1cNC8Ayxfvak3j0QUbCNw3c1oCHrWc).

2.  **Local Execution:**
    If running locally, ensure you have the dependencies installed:
    ```bash
    pip install datasets pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
    ```

## 📈 Results

The final Random Forest model, trained on SMOTE-balanced data, demonstrates robust performance in distinguishing between churned and retained customers, making it a valuable tool for proactive customer retention strategies.
