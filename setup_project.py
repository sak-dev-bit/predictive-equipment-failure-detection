import os
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_directory_tree(base_path="."):
    directories = [
        "data",
        "data/raw",
        "data/processed",
        "notebooks",
        "src",
        "app",
        "mlruns",
        "reports",
        "reports/figures"
    ]
    
    for directory in directories:
        dir_path = Path(base_path) / directory
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            logging.info(f"Directory created/exists: {dir_path}")
        except Exception as e:
            logging.error(f"Error creating directory {dir_path}: {e}")

if __name__ == "__main__":
    create_directory_tree()
