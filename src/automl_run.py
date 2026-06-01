import logging
import pandas as pd
from flaml import AutoML

# Use the train.py imports since it holds data structure logic
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from train import get_features_and_target, group_train_test_split

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_flaml_optimization(df: pd.DataFrame, time_budget: int = 15):
    """
    Runs FLAML AutoML to find the best model for RUL prediction.
    """
    logger.info(f"Starting FLAML AutoML Optimization with time_budget={time_budget}s")
    
    X, y, groups = get_features_and_target(df, target_col='RUL')
    X_train, X_test, y_train, y_test = group_train_test_split(X, y, groups)
    
    automl = AutoML()
    
    settings = {
        "time_budget": time_budget,
        "metric": 'rmse',
        "task": 'regression',
        "estimator_list": ['xgboost', 'rf'],
        "log_file_name": 'flaml_automl.log',
        "verbose": 0
    }
    
    logger.info("Fitting AutoML...")
    automl.fit(X_train=X_train, y_train=y_train, **settings)
    
    best_model = automl
    logger.info(f"AutoML Best Estimator: {automl.best_estimator}")
    logger.info(f"AutoML Best Config: {automl.best_config}")
    
    return best_model
