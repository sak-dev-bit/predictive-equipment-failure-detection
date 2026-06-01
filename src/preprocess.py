import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import logging
from typing import Tuple, List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CMAPSSPreprocessor:
    """
    Production-grade preprocessing class for NASA CMAPSS dataset.
    Handles data loading, RUL calculation, missing values, and scaling.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
        self.op_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
        self.columns = ['unit_number', 'time_in_cycles'] + self.op_cols + self.sensor_cols

    def load_data(self, file_path: str) -> pd.DataFrame:
        """Loads data from the CMAPSS text file."""
        try:
            logger.info(f"Loading data from {file_path}")
            df = pd.read_csv(file_path, sep=r'\s+', header=None, names=self.columns)
            return df
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {e}")
            raise

    def calculate_rul(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculates Remaining Useful Life (RUL) for each engine instance."""
        try:
            logger.info("Calculating Remaining Useful Life (RUL)")
            # Get max cycles for each unit
            max_cycles = df.groupby('unit_number')['time_in_cycles'].max().reset_index()
            max_cycles.columns = ['unit_number', 'max_cycles']
            
            # Merge back to original data
            df = df.merge(max_cycles, on='unit_number', how='left')
            
            # RUL = max_cycles - current cycle
            df['RUL'] = df['max_cycles'] - df['time_in_cycles']
            
            # Drop max_cycles as it's no longer needed
            df.drop(columns=['max_cycles'], inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error calculating RUL: {e}")
            raise

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handles missing values by forward filling then backward filling within each unit."""
        try:
            logger.info("Handling missing values")
            if df.isnull().values.any():
                df = df.groupby('unit_number').ffill().bfill()
            return df
        except Exception as e:
            logger.error(f"Error handling missing values: {e}")
            raise

    def scale_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """Scales/normalizes sensor data and operational settings using StandardScaler."""
        try:
            logger.info("Scaling/normalizing features")
            features_to_scale = self.op_cols + self.sensor_cols
            if is_train:
                df[features_to_scale] = self.scaler.fit_transform(df[features_to_scale])
            else:
                df[features_to_scale] = self.scaler.transform(df[features_to_scale])
            return df
        except Exception as e:
            logger.error(f"Error scaling features: {e}")
            raise

    def process(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """Executes the full preprocessing pipeline."""
        df = self.calculate_rul(df)
        df = self.handle_missing_values(df)
        df = self.scale_features(df, is_train=is_train)
        return df


def generate_mock_cmapss_data(num_units: int = 5, max_cycles: int = 150) -> pd.DataFrame:
    """
    Generates mock CMAPSS data so the pipeline can be tested immediately 
    without downloading the Kaggle dataset.
    """
    logger.info(f"Generating mock data for {num_units} units")
    data = []
    sensor_cols = [f'sensor_{i}' for i in range(1, 22)]
    
    for unit in range(1, num_units + 1):
        # Random number of cycles for each unit
        cycles = np.random.randint(50, max_cycles)
        
        for cycle in range(1, cycles + 1):
            # Generate random operational settings
            op_settings = np.random.uniform(0, 1, 3).tolist()
            
            # Generate random sensor readings. 
            # Adding some slight degradation trend based on cycle ratio for realism
            degradation = cycle / cycles
            sensors = (np.random.randn(21) + degradation).tolist()
            
            row = [unit, cycle] + op_settings + sensors
            data.append(row)
            
    columns = ['unit_number', 'time_in_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + sensor_cols
    df = pd.DataFrame(data, columns=columns)
    
    # Introduce random missing values to test the missing value handler
    mask = np.random.rand(*df[sensor_cols].shape) < 0.05
    df.loc[:, sensor_cols] = df[sensor_cols].mask(mask)
    
    return df

if __name__ == "__main__":
    # Smoke test the pipeline
    logger.info("Running smoke test for preprocess pipeline")
    mock_df = generate_mock_cmapss_data(num_units=3)
    logger.info(f"Mock Data Shape: {mock_df.shape}")
    
    preprocessor = CMAPSSPreprocessor()
    processed_df = preprocessor.process(mock_df, is_train=True)
    
    logger.info(f"Processed Data Shape: {processed_df.shape}")
    logger.info("Sample RUL values:")
    print(processed_df[['unit_number', 'time_in_cycles', 'RUL']].head())
