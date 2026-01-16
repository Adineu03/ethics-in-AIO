"""
Heart Disease ML Pipeline
Handles data preprocessing, model training, and evaluation
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)
from imblearn.over_sampling import SMOTE
from datetime import datetime


def load_and_preprocess_data(filepath='heart_disease_uci.csv'):
    """Load and preprocess the UCI Heart Disease dataset."""
    df = pd.read_csv(filepath)
    
    # Binary target: 0 = no disease, 1 = disease (any level)
    df['target'] = (df['num'] > 0).astype(int)
    
    # Select features for modeling
    feature_cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                    'restecg', 'thalch', 'exang', 'oldpeak']
    
    # Create a copy for modeling
    model_df = df[feature_cols + ['target']].copy()
    
    # Encode categorical variables
    le_sex = LabelEncoder()
    model_df['sex'] = le_sex.fit_transform(model_df['sex'].fillna('Unknown'))
    
    le_cp = LabelEncoder()
    model_df['cp'] = le_cp.fit_transform(model_df['cp'].fillna('Unknown'))
    
    le_restecg = LabelEncoder()
    model_df['restecg'] = le_restecg.fit_transform(model_df['restecg'].fillna('Unknown'))
    
    le_exang = LabelEncoder()
    model_df['exang'] = le_exang.fit_transform(model_df['exang'].astype(str).fillna('Unknown'))
    
    le_fbs = LabelEncoder()
    model_df['fbs'] = le_fbs.fit_transform(model_df['fbs'].astype(str).fillna('Unknown'))
    
    # Fill numeric missing values with median
    for col in ['trestbps', 'chol', 'thalch', 'oldpeak']:
        model_df[col] = model_df[col].fillna(model_df[col].median())
    
    return df, model_df, feature_cols


def train_models(model_df, feature_cols):
    """Train multiple models and return results."""
    X = model_df[feature_cols]
    y = model_df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'fpr': fpr,
            'tpr': tpr,
            'auc': roc_auc,
            'y_test': y_test,
            'y_pred': y_pred
        }
    
    return results, scaler, X_test, y_test


def compute_subgroup_metrics(df, model_df, results, feature_cols, scaler):
    """Compute metrics for subgroups (gender, age)."""
    # Prepare test data with original labels
    X = model_df[feature_cols]
    y = model_df['target']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    test_indices = X_test.index
    df_test = df.loc[test_indices].copy()
    df_test['target'] = y_test.values
    
    X_test_scaled = scaler.transform(X_test)
    
    subgroup_results = {}
    best_model = results['Logistic Regression']['model']
    y_pred = best_model.predict(X_test_scaled)
    df_test['predicted'] = y_pred
    
    # Gender subgroups
    gender_metrics = {}
    for gender in ['Male', 'Female']:
        mask = df_test['sex'] == gender
        if mask.sum() > 0:
            y_true_sub = df_test.loc[mask, 'target']
            y_pred_sub = df_test.loc[mask, 'predicted']
            
            tn, fp, fn, tp = confusion_matrix(y_true_sub, y_pred_sub, labels=[0, 1]).ravel()
            
            gender_metrics[gender] = {
                'accuracy': accuracy_score(y_true_sub, y_pred_sub),
                'precision': precision_score(y_true_sub, y_pred_sub, zero_division=0),
                'recall': recall_score(y_true_sub, y_pred_sub, zero_division=0),
                'f1': f1_score(y_true_sub, y_pred_sub, zero_division=0),
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
                'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
                'count': mask.sum()
            }
    
    # Age subgroups
    df_test['age_group'] = pd.cut(df_test['age'], bins=[0, 50, 100], labels=['<50', '50+'])
    age_metrics = {}
    for age_group in ['<50', '50+']:
        mask = df_test['age_group'] == age_group
        if mask.sum() > 0:
            y_true_sub = df_test.loc[mask, 'target']
            y_pred_sub = df_test.loc[mask, 'predicted']
            
            cm = confusion_matrix(y_true_sub, y_pred_sub, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            age_metrics[age_group] = {
                'accuracy': accuracy_score(y_true_sub, y_pred_sub),
                'precision': precision_score(y_true_sub, y_pred_sub, zero_division=0),
                'recall': recall_score(y_true_sub, y_pred_sub, zero_division=0),
                'f1': f1_score(y_true_sub, y_pred_sub, zero_division=0),
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
                'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
                'count': mask.sum()
            }
    
    return {'gender': gender_metrics, 'age': age_metrics}



def train_models_with_mitigation(model_df, feature_cols):
    """Train models with bias mitigation (SMOTE for class balancing)."""
    X = model_df[feature_cols]
    y = model_df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE for class balancing
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train_balanced, y_train_balanced)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'fpr': fpr,
            'tpr': tpr,
            'auc': roc_auc,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_prob': y_prob
        }
    
    return results, scaler, X_test_scaled, y_test, (X_train, y_train), (X_train_balanced, y_train_balanced)


def find_optimal_threshold(y_test, y_prob, min_precision=0.70):
    """Find optimal decision threshold that maximizes F1 while maintaining minimum precision."""
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    
    # Find threshold that maximizes F1 score while maintaining minimum precision
    best_threshold = 0.5
    best_f1 = 0
    
    for i, (p, r, t) in enumerate(zip(precisions[:-1], recalls[:-1], thresholds)):
        if p >= min_precision:
            f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t
    
    # Ensure threshold is reasonable (between 0.3 and 0.6)
    best_threshold = max(0.3, min(0.6, best_threshold))
    
    return best_threshold, precisions, recalls, thresholds


def apply_threshold(y_prob, threshold):
    """Apply custom threshold to probabilities."""
    return (y_prob >= threshold).astype(int)


def get_feature_importance(model, feature_cols, model_name):
    """Extract feature importance from trained model."""
    if model_name == 'Logistic Regression':
        importance = np.abs(model.coef_[0])
    else:  # Tree-based models
        importance = model.feature_importances_
    
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importance
    }).sort_values('Importance', ascending=False)
    
    return importance_df


def compute_subgroup_metrics_mitigated(df, model_df, model, feature_cols, scaler, threshold=0.5):
    """Compute metrics for subgroups with mitigated model."""
    X = model_df[feature_cols]
    y = model_df['target']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    test_indices = X_test.index
    df_test = df.loc[test_indices].copy()
    df_test['target'] = y_test.values
    
    X_test_scaled = scaler.transform(X_test)
    
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = apply_threshold(y_prob, threshold)
    df_test['predicted'] = y_pred
    
    # Gender subgroups
    gender_metrics = {}
    for gender in ['Male', 'Female']:
        mask = df_test['sex'] == gender
        if mask.sum() > 0:
            y_true_sub = df_test.loc[mask, 'target']
            y_pred_sub = df_test.loc[mask, 'predicted']
            
            cm = confusion_matrix(y_true_sub, y_pred_sub, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            gender_metrics[gender] = {
                'accuracy': accuracy_score(y_true_sub, y_pred_sub),
                'precision': precision_score(y_true_sub, y_pred_sub, zero_division=0),
                'recall': recall_score(y_true_sub, y_pred_sub, zero_division=0),
                'f1': f1_score(y_true_sub, y_pred_sub, zero_division=0),
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
                'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
                'count': mask.sum()
            }
    
    # Age subgroups
    df_test['age_group'] = pd.cut(df_test['age'], bins=[0, 50, 100], labels=['<50', '50+'])
    age_metrics = {}
    for age_group in ['<50', '50+']:
        mask = df_test['age_group'] == age_group
        if mask.sum() > 0:
            y_true_sub = df_test.loc[mask, 'target']
            y_pred_sub = df_test.loc[mask, 'predicted']
            
            cm = confusion_matrix(y_true_sub, y_pred_sub, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            age_metrics[age_group] = {
                'accuracy': accuracy_score(y_true_sub, y_pred_sub),
                'precision': precision_score(y_true_sub, y_pred_sub, zero_division=0),
                'recall': recall_score(y_true_sub, y_pred_sub, zero_division=0),
                'f1': f1_score(y_true_sub, y_pred_sub, zero_division=0),
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
                'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
                'count': mask.sum()
            }
    
    return {'gender': gender_metrics, 'age': age_metrics}
