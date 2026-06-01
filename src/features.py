import pandas as pd
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Feature engineering layer for calculating rolling metrics and rate of change.
    """
    def __init__(self, window_sizes=[5, 10]):
        self.window_sizes = window_sizes
        self.sensor_cols = [f'sensor_{i}' for i in range(1, 22)]

    def calculate_rolling_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates rolling mean and rolling standard deviation over specified window sizes.
        Groups by 'unit_number' to avoid leaking data between different engines.
        """
        logger.info(f"Calculating rolling mean and standard deviation for windows: {self.window_sizes}")
        df_out = df.copy()
        
        try:
            for w in self.window_sizes:
                for col in self.sensor_cols:
                    if col in df_out.columns:
                        grouped = df_out.groupby('unit_number')[col]
                        
                        # Calculate rolling mean
                        df_out[f'{col}_roll_mean_{w}'] = grouped.transform(
                            lambda x: x.rolling(window=w, min_periods=1).mean()
                        )
                        
                        # Calculate rolling standard deviation (fill NaN with 0 for single periods)
                        df_out[f'{col}_roll_std_{w}'] = grouped.transform(
                            lambda x: x.rolling(window=w, min_periods=1).std().fillna(0)
                        )
            return df_out
        except Exception as e:
            logger.error(f"Error calculating rolling metrics: {e}")
            raise

    def calculate_rate_of_change(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates the rate-of-change (difference from previous cycle) for each sensor.
        Groups by 'unit_number' to avoid cross-engine differences.
        """
        logger.info("Calculating rate of change for sensor channels")
        df_out = df.copy()
        
        try:
            for col in self.sensor_cols:
                if col in df_out.columns:
                    grouped = df_out.groupby('unit_number')[col]
                    # Compute difference and fill first row NaN with 0
                    df_out[f'{col}_roc'] = grouped.diff().fillna(0)
            return df_out
        except Exception as e:
            logger.error(f"Error calculating rate of change: {e}")
            raise

    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Executes the full feature engineering pipeline."""
        logger.info("Starting feature engineering pipeline")
        df = self.calculate_rolling_metrics(df)
        df = self.calculate_rate_of_change(df)
        logger.info("Feature engineering complete")
        return df

if __name__ == "__main__":
    # Smoke test the feature engineering pipeline
    from preprocess import generate_mock_cmapss_data, CMAPSSPreprocessor
    
    logger.info("Running smoke test for feature engineering pipeline")
    
    # Generate mock data and preprocess it
    mock_df = generate_mock_cmapss_data(num_units=2)
    preprocessor = CMAPSSPreprocessor()
    processed_df = preprocessor.process(mock_df)
    
    # Run feature engineering
    engineer = FeatureEngineer(window_sizes=[5])
    features_df = engineer.generate_features(processed_df)
    
    logger.info(f"Features Data Shape: {features_df.shape}")
    sample_cols = ['unit_number', 'time_in_cycles', 'sensor_1', 'sensor_1_roll_mean_5', 'sensor_1_roll_std_5', 'sensor_1_roc']
    print(f"Sample Features:\n{features_df[sample_cols].head()}")
