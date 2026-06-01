import pandas as pd
import numpy as np
import logging
import os
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error
)
import joblib
from typing import Tuple, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(file_path: str = None) -> pd.DataFrame:
    """Loads processed dataset. Generates mock data if no file is provided."""
    if file_path and os.path.exists(file_path):
        logger.info(f"Loading data from {file_path}")
        return pd.read_csv(file_path)
    else:
        logger.warning("No data file found. Generating mock data for training.")
        # Fallback to mock data for immediate testing
        from preprocess import generate_mock_cmapss_data, CMAPSSPreprocessor
        from features import FeatureEngineer
        
        raw_df = generate_mock_cmapss_data(num_units=15, max_cycles=100)
        preprocessor = CMAPSSPreprocessor()
        processed_df = preprocessor.process(raw_df)
        
        engineer = FeatureEngineer(window_sizes=[5, 10])
        features_df = engineer.generate_features(processed_df)
        
        # Drop NaNs created by rolling windows
        return features_df.dropna().reset_index(drop=True)

def create_classification_target(df: pd.DataFrame, threshold: int = 30) -> pd.DataFrame:
    """Creates the binary classification target label."""
    try:
        logger.info(f"Creating classification target: label=1 if RUL <= {threshold}")
        df_class = df.copy()
        df_class['label'] = (df_class['RUL'] <= threshold).astype(int)
        return df_class
    except Exception as e:
        logger.error(f"Error creating classification target: {e}")
        raise

def get_features_and_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separates features, target, and grouping variable."""
    try:
        # Ensure we don't leak identifiers or other targets
        exclude_cols = ['unit_number', 'time_in_cycles', 'RUL', 'label']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols]
        y = df[target_col]
        groups = df['unit_number']
        return X, y, groups
    except Exception as e:
        logger.error(f"Error separating features and target: {e}")
        raise

def group_train_test_split(X: pd.DataFrame, y: pd.Series, groups: pd.Series, test_size: float = 0.2) -> Tuple:
    """Splits data into train and test sets without leaking groups (engines) across splits."""
    try:
        logger.info(f"Performing group-aware train-test split (test_size={test_size})")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups))
        
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        return X_train, X_test, y_train, y_test
    except Exception as e:
        logger.error(f"Error splitting data: {e}")
        raise

def train_classification_model(df: pd.DataFrame):
    """Trains and evaluates the Random Forest classification model."""
    logger.info("=== Starting Classification Pipeline (Failure Prediction) ===")
    
    df_class = create_classification_target(df)
    X, y, groups = get_features_and_target(df_class, target_col='label')
    X_train, X_test, y_train, y_test = group_train_test_split(X, y, groups)
    
    params = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'random_state': 42
    }
    
    mlflow.set_experiment("Predictive_Maintenance")
    with mlflow.start_run(run_name="RF_Classification"):
        try:
            pipeline = Pipeline([
                ('classifier', RandomForestClassifier(**params))
            ])
            
            logger.info("Training RandomForestClassifier...")
            pipeline.fit(X_train, y_train)
            
            y_pred = pipeline.predict(X_test)
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1_score': f1_score(y_test, y_pred, zero_division=0)
            }
            logger.info(f"Classification Metrics: {metrics}")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics({
                'accuracy': metrics['accuracy'], 
                'f1_score': metrics['f1_score']
            })
            mlflow.sklearn.log_model(pipeline, "model")
            
            # Save locally
            os.makedirs("models", exist_ok=True)
            model_path = "models/rf_classifier.pkl"
            joblib.dump(pipeline, model_path)
            logger.info(f"Model saved locally to {model_path}")
            
        except Exception as e:
            logger.error(f"Error in classification training: {e}")
            raise

def train_regression_model(df: pd.DataFrame):
    """Trains and evaluates the XGBoost regression model for RUL prediction."""
    logger.info("=== Starting Regression Pipeline (RUL Prediction) ===")
    
    X, y, groups = get_features_and_target(df, target_col='RUL')
    X_train, X_test, y_train, y_test = group_train_test_split(X, y, groups)
    
    params = {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': 42
    }
    
    mlflow.set_experiment("Predictive_Maintenance")
    with mlflow.start_run(run_name="XGB_Regression"):
        try:
            pipeline = Pipeline([
                ('regressor', XGBRegressor(**params))
            ])
            
            logger.info("Training XGBRegressor...")
            pipeline.fit(X_train, y_train)
            
            y_pred = pipeline.predict(X_test)
            
            # Calculate metrics
            metrics = {
                'r2': r2_score(y_test, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
            }
            logger.info(f"Regression Metrics: {metrics}")
            
            # Log to MLflow
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            
            # Log using mlflow.xgboost (specific to the model component)
            xgb_model = pipeline.named_steps['regressor']
            mlflow.xgboost.log_model(xgb_model, "xgb_model")
            
            # Save locally
            os.makedirs("models", exist_ok=True)
            model_path = "models/xgb_regressor.json"
            xgb_model.save_model(model_path)
            logger.info(f"Model saved locally to {model_path}")
            
        except Exception as e:
            logger.error(f"Error in regression training: {e}")
            raise

if __name__ == "__main__":
    try:
        # Load Data
        df = load_data()
        
        # Train Models
        train_classification_model(df)
        train_regression_model(df)
        
        logger.info("All training pipelines completed successfully.")
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
