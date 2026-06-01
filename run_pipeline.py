import os
import logging
import pandas as pd
import datetime

from src.preprocess import CMAPSSPreprocessor
from src.features import FeatureEngineer
from src.automl_run import run_flaml_optimization
from src.evaluate import run_evaluation
from src.database import DatabaseManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Orchestrator")

def main():
    logger.info("=== Starting End-to-End Predictive Maintenance Pipeline ===")
    
    data_path = os.path.join("data", "processed", "train_FD001.txt")
    
    # 1. Preprocessing
    logger.info("1. Preprocessing Data...")
    preprocessor = CMAPSSPreprocessor()
    if os.path.exists(data_path):
        raw_df = preprocessor.load_data(data_path)
    else:
        logger.warning(f"Data file not found at {data_path}. Using mock data.")
        from src.preprocess import generate_mock_cmapss_data
        raw_df = generate_mock_cmapss_data(num_units=10)
        
    processed_df = preprocessor.process(raw_df)
    
    # 2. Feature Engineering
    logger.info("2. Feature Engineering...")
    engineer = FeatureEngineer(window_sizes=[5, 10])
    features_df = engineer.generate_features(processed_df)
    features_df = features_df.dropna().reset_index(drop=True)
    
    # 3. AutoML Training
    logger.info("3. Training Model via AutoML...")
    best_model = run_flaml_optimization(features_df, time_budget=30)
    
    # 4. Evaluation & SHAP
    logger.info("4. Evaluating Model and Generating Reports...")
    run_evaluation(best_model, features_df, output_dir="reports")
    
    # 5. Database Logging (Simulating Inference)
    logger.info("5. Logging sample inferences to SQLite Database...")
    db = DatabaseManager("inference.db")
    
    # Predict on a sample to populate the database for the dashboard
    sample_eval = features_df.head(20)
    exclude_cols = ['unit_number', 'time_in_cycles', 'RUL', 'label']
    feature_cols = [col for col in features_df.columns if col not in exclude_cols]
    
    sample_preds = best_model.predict(sample_eval[feature_cols])
    timestamp = datetime.datetime.now().isoformat()
    
    for idx, row in sample_eval.iterrows():
        # Heuristic failure probability mapping for DB schema display purposes
        prob = max(0.0, min(1.0, 1.0 - (sample_preds[idx] / 150.0)))
        db.insert_log(
            engine_id=int(row['unit_number']),
            cycle=int(row['time_in_cycles']),
            predicted_rul=float(sample_preds[idx]),
            failure_probability=float(prob),
            timestamp=timestamp
        )
        
    db.close()
    logger.info("=== Pipeline Completed Successfully! ===")
    logger.info("You can now run 'streamlit run app/app.py' to view the results.")

if __name__ == "__main__":
    main()
