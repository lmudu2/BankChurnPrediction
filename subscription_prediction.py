import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

def perform_eda(df):
    """
    Performs Exploratory Data Analysis (EDA) including stats and visualizations.
    """
    print("\n--- Exploratory Data Analysis ---")
    
    # 1. Dataset Info
    print("\n[1] Dataset Information:")
    df.info()
    
    # 2. Statistical Summary
    print("\n[2] Statistical Summary (Numerical):")
    print(df.describe())
    
    # 3. Missing Values
    print("\n[3] Missing Values:")
    print(df.isnull().sum())
    
    # 4. Univariate Analysis (Categorical)
    categorical_cols = df.select_dtypes(include='object').columns
    if len(categorical_cols) > 0:
        print(f"\n[4] Categorical Columns: {list(categorical_cols)}")
        for col in categorical_cols:
            print(f"\nUnique values for {col}:")
            print(df[col].unique())
            
        # Plot Countplots for Categorical Variables
        n_cols = 3
        n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
        
        plt.figure(figsize=(18, 5 * n_rows))
        for i, col in enumerate(categorical_cols):
            ax = plt.subplot(n_rows, n_cols, i + 1)
            sns.countplot(y=col, data=df, order = df[col].value_counts().index, ax=ax)
            ax.set_title(f'Distribution of {col}')
            
        plt.tight_layout()
        plt.savefig("categorical_distributions.png")
        print("Saved categorical distributions to 'categorical_distributions.png'")
        
    # 5. Correlation Matrix (Numerical)
    numerical_cols = df.select_dtypes(include=np.number).columns
    if len(numerical_cols) > 1:
        print("\n[5] Correlation Matrix:")
        plt.figure(figsize=(10, 8))
        sns.heatmap(df[numerical_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Correlation Matrix')
        plt.savefig("correlation_matrix.png")
        print("Saved correlation matrix to 'correlation_matrix.png'")

def handle_outliers(df):
    """
    Handles outliers using IQR method for specific skewed columns.
    """
    print("\n--- Handling Outliers ---")
    skewed_cols = ['account_balance', 'number_of_calls_in_ad_campaign']
    print(f"Applying IQR method to: {skewed_cols}")
    
    for col in skewed_cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap values
            df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
            df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
    return df

def feature_engineering(df):
    """
    Performs specific feature engineering steps from the notebook.
    """
    print("\n--- Feature Engineering ---")
    
    # 1. Zero-Inflation Logic
    print("Handling Zero-Inflation for 'days_since_last_contact_of_previous_campaign'...")
    if 'days_since_last_contact_of_previous_campaign' in df.columns:
        df['days_since_last_contact_of_previous_campaign'] = df['days_since_last_contact_of_previous_campaign'].apply(lambda x: 0 if x == -1 else x)
        
    # 2. Scaling Age
    print("Scaling 'age' column...")
    if 'age' in df.columns:
        scaler = StandardScaler()
        df['age'] = scaler.fit_transform(df[['age']])
        
    return df

def plot_feature_importance(rf, feature_names):
    """
    Plots feature importance from the Random Forest model.
    """
    print("\n--- Plotting Feature Importance ---")
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Create Series for easier plotting
    feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_importances, y=feature_importances.index)
    plt.xlabel('Feature Importance')
    plt.ylabel('Features')
    plt.title('Random Forest Feature Importance')
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    print("Saved feature importance plot to 'feature_importance.png'")

def main():
    print("Loading dataset 'mstz/bank' (Bank Marketing)...")
    # 1. Load Data
    ds = load_dataset("mstz/bank")
    df = pd.DataFrame(ds['train'])
    
    print(f"Initial shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # 2. Preprocessing (Duplicates)
    duplicates = df.duplicated().sum()
    print(f"Duplicates found: {duplicates}")
    if duplicates > 0:
        df.drop_duplicates(inplace=True)
        
    # 3. EDA
    perform_eda(df)
    
    # 4. Outlier Handling (Before split/encoding usually, following notebook flow)
    df = handle_outliers(df)
    
    # 5. Feature Engineering (Zero Inflation & Scaling)
    df = feature_engineering(df)
    
    # Target identification
    target_col = 'successful_subscription'
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
        
    y = df[target_col]
    X = df.drop(target_col, axis=1)
    
    # Encode Categorical Features
    print("\nEncoding categorical features...")
    X = pd.get_dummies(X, drop_first=True)
    
    # 6. Train/Test Split
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 7. Handle Imbalance (SMOTE)
    print("Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    try:
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        print(f"Training set shape after SMOTE: {X_resampled.shape}")
    except ValueError as e:
        print(f"SMOTE failed: {e}")
        return

    # 8. Model Training
    print("Training Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_resampled, y_resampled)
    
    # 9. Evaluation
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
        
    # 10. Feature Importance
    plot_feature_importance(rf, X.columns)

if __name__ == "__main__":
    main()
