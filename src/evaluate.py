import os
import logging
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
import shap

import sys
sys.path.insert(0, os.path.dirname(__file__))
from train import get_features_and_target, group_train_test_split

logger = logging.getLogger(__name__)

def run_evaluation(model, df: pd.DataFrame, output_dir: str = "reports"):
    """
    Generates evaluation plots and SHAP explainability visualizations.
    """
    logger.info("Starting Evaluation Pipeline...")
    os.makedirs(output_dir, exist_ok=True)
    
    X, y, groups = get_features_and_target(df, target_col='RUL')
    X_train, X_test, y_train, y_test = group_train_test_split(X, y, groups)
    
    logger.info("Generating predictions...")
    y_pred = model.predict(X_test)
    
    # 1. R2 Plot
    logger.info("Generating R2 Plot...")
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color='#00BFFF')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual RUL')
    plt.ylabel('Predicted RUL')
    plt.title(f'Actual vs Predicted RUL (R²: {r2_score(y_test, y_pred):.3f})')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'r2_plot.png'))
    plt.close()
    
    # 2. RMSE Plot
    logger.info("Generating Residuals (RMSE) Plot...")
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.5, color='#FF4500')
    plt.hlines(0, y_pred.min(), y_pred.max(), colors='black', linestyles='dashed')
    plt.xlabel('Predicted RUL')
    plt.ylabel('Residuals')
    plt.title(f'Residuals Plot (RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f})')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rmse_plot.png'))
    plt.close()
    
    # 3. Feature Importance
    logger.info("Generating Feature Importance Plot...")
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[-15:] # Top 15
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(indices)), importances[indices], align='center', color='#32CD32')
        plt.yticks(range(len(indices)), [X_test.columns[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.title('Top 15 Feature Importances')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'))
        plt.close()
    else:
        plt.figure()
        plt.text(0.5, 0.5, 'Feature Importance Not Available', ha='center', va='center')
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'))
        plt.close()
        
    # 4. SHAP Plot
    logger.info("Generating SHAP Importance Plot...")
    try:
        # Use KernelExplainer for pipeline/wrapper compatibility
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Sample 50 for background, 100 for evaluation to keep it fast
            background = shap.sample(X_test, 50)
            explainer = shap.KernelExplainer(model.predict, background)
            shap_values = explainer.shap_values(X_test.head(100))
        
        plt.figure()
        shap.summary_plot(shap_values, X_test.head(100), show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_importance.png'))
        plt.close()
        logger.info("SHAP plot generated successfully.")
    except Exception as e:
        logger.error(f"Failed to generate SHAP plot: {e}")
        plt.figure()
        plt.text(0.5, 0.5, 'SHAP Generation Failed', ha='center', va='center')
        plt.savefig(os.path.join(output_dir, 'shap_importance.png'))
        plt.close()
