import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

def load_and_preprocess_data():
    """
    Loads the dataset and performs initial preprocessing.
    """
    print("Loading dataset 'mstz/bank'...")
    ds = load_dataset("mstz/bank")
    df = pd.DataFrame(ds['train'])
    
    print(f"Initial shape: {df.shape}")
    
    # Check for nulls
    if df.isnull().sum().sum() > 0:
        print("Warning: Null values found.")
    else:
        print("No null values found.")
        
    # Remove duplicates
    duplicates = df.duplicated().sum()
    print(f"Duplicates found: {duplicates}")
    if duplicates > 0:
        df.drop_duplicates(inplace=True)
        print(f"Shape after removing duplicates: {df.shape}")
        
    return df

def feature_engineering(df):
    """
    Performs feature engineering: One-Hot Encoding and Scaling.
    """
    print("Performing feature engineering...")
    
    # Separate numeric and categorical
    numerical_cols = df.select_dtypes(include=np.number).columns
    categorical_cols = df.select_dtypes(include='object').columns
    
    # Label Encoding for binary/simple features if needed, 
    # but strictly following the notebook's approach of One-Hot Encoding (get_dummies)
    # The notebook output suggested get_dummies or similar. 
    # Let's use get_dummies for categorical columns.
    
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # The notebook mentioned scaling 'age' or similar numerical columns.
    # We'll simplisticly scale key numerical features if variance is high, 
    # or leave as is for Random Forest which is robust to scaling.
    # Notebook mentioned "Scale the age col".
    
    # Simple Min-Max scaling for age
    if 'age' in df_encoded.columns:
        df_encoded['age'] = (df_encoded['age'] - df_encoded['age'].min()) / (df_encoded['age'].max() - df_encoded['age'].min())
        
    return df_encoded

def train_model(df):
    """
    Trains the Random Forest model with SMOTE.
    """
    X = df.drop('y', axis=1) # Assuming 'y' is the target based on standard bank datasets
    # Verify target column name. In 'mstz/bank', usually 'y' is the target?
    # Checking dataset info from similar sources, often 'y'.
    # If 'y' was in categorical_cols, it's now 'y_yes' or similar due to get_dummies.
    
    # Let's inspect columns to identify target.
    # Common target for bank marketing is 'y'.
    
    target_col = [c for c in df.columns if c.startswith('y_')]
    if not target_col:
        # Maybe it wasn't encoded?
        if 'y' in df.columns:
            # Encoding y manually to be safe
            le = LabelEncoder()
            df['y'] = le.fit_transform(df['y'])
            X = df.drop('y', axis=1)
            y = df['y']
        else:
             raise ValueError("Could not identify target column 'y'")
    else:
        # If get_dummies was used on 'y' (e.g. y_yes), we need to handle it.
        # Usually we separate target BEFORE get_dummies if we want to keep it simple.
        # Let's re-adjust: drop 'y' from categorical for dummy encoding, encode 'y' separately.
        pass

    return X, y

def main():
    # 1. Load Data
    ds = load_dataset("mstz/bank")
    df = pd.DataFrame(ds['train'])
    
    # 2. Preprocessing
    df.drop_duplicates(inplace=True)
    
    # Separate Features and Target
    # 'y' is likely 'yes'/'no'
    y = df['y'].apply(lambda x: 1 if x == 'yes' else 0)
    X = df.drop('y', axis=1)
    
    # Encode Categorical Features
    X = pd.get_dummies(X, drop_first=True)
    
    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Handle Imbalance (SMOTE)
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"Training set shape after SMOTE: {X_resampled.shape}")
    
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

if __name__ == "__main__":
    main()
