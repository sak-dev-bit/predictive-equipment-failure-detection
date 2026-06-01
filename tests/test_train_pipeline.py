import os
import sys
import time
import logging
import joblib
import xgboost as xgb
import mlflow
from mlflow.tracking import MlflowClient

# Ensure execution from project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(PROJECT_ROOT)

# Add src to path so we can import from it
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from train import train_classification_model, train_regression_model, load_data

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_pipeline():
    start_time = time.time()
    logger.info("=== Starting Training Pipeline Tests ===")
    
    # 1. Clean MLflow runs before test (Bonus)
    client = MlflowClient()
    experiment_name = "Predictive_Maintenance"
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment:
        logger.info(f"Cleaning up previous MLflow runs for experiment: {experiment_name}")
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        for run in runs:
            # We wrap in a try-except for flaky deletions (Bonus: Add retry logic)
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    client.delete_run(run.info.run_id)
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.warning(f"Failed to delete run {run.info.run_id}: {e}")
                    time.sleep(1)
            
    # 2. Setup (mock data creation) & Pipeline execution
    try:
        logger.info("Loading mock data...")
        df = load_data()
        assert df is not None and not df.empty, "Mock data generation failed: DataFrame is empty."
        
        logger.info("Executing classification training...")
        train_classification_model(df)
        
        logger.info("Executing regression training...")
        train_regression_model(df)
    except AssertionError as e:
        logger.error(f"Assertion failed during execution: {e}")
        raise
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
        raise

    # 3. Model validation & Artifact checks
    models_dir = os.path.join(PROJECT_ROOT, 'models')
    rf_model_path = os.path.join(models_dir, 'rf_classifier.pkl')
    xgb_model_path = os.path.join(models_dir, 'xgb_regressor.json')
    
    logger.info("Validating saved model artifacts...")
    # Check Random Forest Model
    assert os.path.exists(rf_model_path), f"RF model file not found: {rf_model_path}"
    assert os.path.getsize(rf_model_path) > 0, "RF model file is empty."
    try:
        rf_pipeline = joblib.load(rf_model_path)
        assert rf_pipeline is not None, "Failed to load RF model via joblib."
    except Exception as e:
        assert False, f"Error loading RF model: {e}"
        
    # Check XGBoost Model
    assert os.path.exists(xgb_model_path), f"XGBoost model file not found: {xgb_model_path}"
    assert os.path.getsize(xgb_model_path) > 0, "XGBoost model file is empty."
    try:
        xgb_model = xgb.XGBRegressor()
        xgb_model.load_model(xgb_model_path)
        assert xgb_model is not None, "Failed to load XGBoost model via xgboost."
    except Exception as e:
        assert False, f"Error loading XGBoost model: {e}"
        
    # 4. MLflow Logging Verification (CORE PART)
    logger.info("Verifying MLflow logs...")
    experiment = client.get_experiment_by_name(experiment_name)
    assert experiment is not None, f"MLflow Experiment '{experiment_name}' does not exist."
    
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) >= 2, f"Expected at least 2 MLflow runs, found {len(runs)}"
    
    run_names = [run.data.tags.get('mlflow.runName') for run in runs]
    assert 'RF_Classification' in run_names, "RF_Classification run not found in MLflow."
    assert 'XGB_Regression' in run_names, "XGB_Regression run not found in MLflow."
    
    for run in runs:
        run_name = run.data.tags.get('mlflow.runName')
        params = run.data.params
        metrics = run.data.metrics
        
        # Verify Parameters
        assert 'n_estimators' in params, f"'n_estimators' parameter missing in run: {run_name}"
        assert 'max_depth' in params, f"'max_depth' parameter missing in run: {run_name}"
        
        # Verify Metrics specific to run
        if run_name == 'RF_Classification':
            assert 'accuracy' in metrics, f"'accuracy' metric missing in run: {run_name}"
            assert 'f1_score' in metrics, f"'f1_score' metric missing in run: {run_name}"
        elif run_name == 'XGB_Regression':
            assert 'learning_rate' in params, f"'learning_rate' parameter missing in run: {run_name}"
            assert 'r2' in metrics, f"'r2' metric missing in run: {run_name}"
            assert 'rmse' in metrics, f"'rmse' metric missing in run: {run_name}"

    elapsed_time = time.time() - start_time
    logger.info(f"=== All validations passed successfully! Execution time: {elapsed_time:.2f} seconds ===")

if __name__ == "__main__":
    test_pipeline()
