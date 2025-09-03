# train.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier
import joblib

DATA_PATH = "data/Telco-Customer-Churn.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def preprocess_and_train(df):
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(" ", np.nan), errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    y = df['Churn'].map({'Yes':1, 'No':0})
    X = df.drop(columns=['Churn'])
    numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object','category']).columns.tolist()
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor=ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ], remainder='drop'
    )
    model=XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    pipe = Pipeline(steps=[('preprocessor', preprocessor),
                           ('model', model)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print("Training model...")

    pipe.fit(X_train, y_train)
    y_pred_proba = pipe.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC on test set: {auc:.4f}")
    y_pred = (y_pred_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred))

    joblib.dump(pipe, os.path.join(MODEL_DIR, "pipeline.pkl"))
    print(f"Saved pipeline to {os.path.join(MODEL_DIR, 'pipeline.pkl')}")
    return pipe

if __name__ == "__main__":
    df = load_data()
    pipeline = preprocess_and_train(df)
