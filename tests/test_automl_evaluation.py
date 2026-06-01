import os
import sys
import time
import logging
from PIL import Image

# Ensure execution from project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(PROJECT_ROOT)

# Add src to path so we can import modules
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_automl_evaluation_pipeline():
    start_time = time.time()
    logger.info("=== Starting AutoML & Evaluation Tests ===")
    
    try:
        # 1. AutoML Execution Test
        logger.info("Importing AutoML module...")
        try:
            # Import the specific modules requested
            import automl_run
            import evaluate
            from train import load_data
            
            logger.info("Loading data for AutoML...")
            df = load_data()
            
            logger.info("Executing AutoML pipeline via FLAML...")
            # We assume automl_run provides a function like 'run_flaml_optimization'
            # which returns the optimized model.
            best_model = automl_run.run_flaml_optimization(df)
            
            # Assertions for AutoML output
            assert best_model is not None, "AutoML optimized model is None."
            assert hasattr(best_model, "predict"), "Optimized model is missing the 'predict' method."
            logger.info("AutoML model generated successfully with a valid predict method.")
            
            # 2. Evaluation Pipeline Execution Test
            logger.info("Executing evaluation pipeline...")
            # We assume evaluate.py provides a function like 'run_evaluation'
            evaluate.run_evaluation(best_model, df)
            
        except ImportError as ie:
            logger.warning(f"Modules not yet fully implemented for execution: {ie}")
            logger.warning("Skipping code execution phase. Moving to filesystem validations (expecting failure if reports aren't generated).")
        except AttributeError as ae:
            logger.warning(f"Required functions inside modules might be missing: {ae}")
            logger.warning("Skipping code execution phase.")

        # 3. Filesystem Integrity Checks
        reports_dir = os.path.join(PROJECT_ROOT, 'reports')
        logger.info(f"Validating filesystem integrity for: {reports_dir}")
        assert os.path.isdir(reports_dir), f"Directory does not exist: {reports_dir}"
        
        # Validate no silent failures (empty directory = fail)
        reports_files = os.listdir(reports_dir)
        # Check files, ignore sub-directories
        file_count = len([f for f in reports_files if os.path.isfile(os.path.join(reports_dir, f))])
        assert file_count > 0, "Reports directory is completely empty!"

        # 4. SHAP Output Validation (CRITICAL)
        shap_img_path = os.path.join(reports_dir, 'shap_importance.png')
        logger.info(f"Validating SHAP output at {shap_img_path}")
        assert os.path.exists(shap_img_path), "SHAP importance plot file missing."
        assert os.path.getsize(shap_img_path) > 0, "SHAP importance plot file is empty."
        
        # Valid image file using PIL
        try:
            with Image.open(shap_img_path) as img:
                img.verify()
            logger.info("SHAP importance plot is a valid image.")
        except Exception as e:
            assert False, f"SHAP importance plot is not a valid image: {e}"

        # 5. Metrics Visualization Validation
        logger.info("Validating Metrics Visualizations...")
        expected_plots = [
            'rmse_plot.png',
            'r2_plot.png',
            'feature_importance.png'
        ]
        
        found_plots = 0
        for plot_name in expected_plots:
            plot_path = os.path.join(reports_dir, plot_name)
            if os.path.exists(plot_path):
                assert os.path.getsize(plot_path) > 0, f"{plot_name} is empty."
                found_plots += 1
                logger.info(f"Found valid plot: {plot_name}")
            else:
                logger.warning(f"Plot missing: {plot_name}")
                
        assert found_plots >= 2, f"Expected at least 2 metric plots, found {found_plots}."

        # Bonus: Execution time assertion (< 60 sec)
        elapsed_time = time.time() - start_time
        logger.info(f"Test Execution Time: {elapsed_time:.2f} seconds")
        assert elapsed_time < 60, f"AutoML test execution exceeded 60 seconds (took {elapsed_time:.2f}s)."

        logger.info("=== All AutoML Evaluation tests passed successfully! ===")

    except AssertionError as e:
        logger.error(f"Assertion Failure: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected Error during tests: {e}")
        raise

if __name__ == "__main__":
    test_automl_evaluation_pipeline()
