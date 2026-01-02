import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE

def main():
    print("Loading dataset 'mstz/bank' (Bank Marketing)...")
    # 1. Load Data
    ds = load_dataset("mstz/bank")
    df = pd.DataFrame(ds['train'])
    
    print(f"Initial shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # 2. Preprocessing
    duplicates = df.duplicated().sum()
    print(f"Duplicates found: {duplicates}")
    if duplicates > 0:
        df.drop_duplicates(inplace=True)
    
    # Target identification
    target_col = 'successful_subscription'
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
        
    y = df[target_col] # Already 0/1 based on checks
    X = df.drop(target_col, axis=1)
    
    # Encode Categorical Features
    # The dataset has columns like 'job', 'marital_status', etc.
    print("Encoding categorical features...")
    X = pd.get_dummies(X, drop_first=True)
    
    # 3. Train/Test Split
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Handle Imbalance (SMOTE)
    print("Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    try:
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        print(f"Training set shape after SMOTE: {X_resampled.shape}")
    except ValueError as e:
        print(f"SMOTE failed (possibly due to string columns remaining?): {e}")
        return

    # 5. Model Training
    print("Training Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_resampled, y_resampled)
    
    # 6. Evaluation
    print("\n--- Model Evaluation ---")
    y_pred = rf.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    try:
        roc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
        print(f"ROC AUC Score: {roc:.4f}")
    except Exception as e:
        print(f"Could not calculate ROC AUC: {e}")

if __name__ == "__main__":
    main()
