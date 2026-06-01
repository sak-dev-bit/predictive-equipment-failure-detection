# ⚡ Predictive Equipment Failure Detection System

An end-to-end Machine Learning pipeline for industrial sensor data, specifically architected and aligned with **Eaton's Power Management domain**. This project proactively monitors critical equipment (such as UPS modules and Power Distribution Units) to predict their Remaining Useful Life (RUL) and issue alerts before catastrophic failures occur.

## 🚀 Features & Architecture

This system represents a production-grade ML architecture, broken down into modular components:

1. **Data Preprocessing (`src/preprocess.py`)**: 
   - Handles the ingestion of NASA CMAPSS format time-series sensor data.
   - Calculates Remaining Useful Life (RUL) automatically.
   - Cleans missing values and scales features using `StandardScaler`.
2. **Feature Engineering (`src/features.py`)**: 
   - Generates complex temporal features.
   - Calculates rolling metrics (mean, standard deviation) over variable window sizes.
   - Computes rate-of-change metrics for high-volatility sensor channels.
3. **AutoML Optimization (`src/automl_run.py`)**: 
   - Dynamically searches for the best model architecture (XGBoost, Random Forest) using **FLAML**.
   - Strict adherence to time-budgeting and RMSE minimization.
4. **Model Evaluation & Explainability (`src/evaluate.py`)**: 
   - Produces exhaustive visual metrics (R² and RMSE Residual plots).
   - Integrates **SHAP** (KernelExplainer) to demystify feature importance and ensure transparent AI decisions.
5. **Database Storage Layer (`src/database.py`)**: 
   - A fast, disk-less compatible `SQLite` abstraction.
   - Logs real-time ML inferences and handles complex analytical queries to aggregate fleet-wide statistics.
6. **Dashboard UI (`app/app.py`)**: 
   - A stunning, dark-mode focused **Streamlit** dashboard.
   - Specifically themed for Eaton's Power Management ecosystem.
   - Visualizes live Critical UPS Modules, High-Risk Units, and Fleet Average RUL.

## 📁 Directory Structure

```text
├── app/
│   └── app.py                     # Streamlit dashboard
├── data/
│   ├── processed/                 # Cleaned data / Extracted datasets
│   └── raw/                       # Raw sensor CSV files
├── reports/                       # Generated Artifacts (SHAP, Metrics)
├── screenshot/                    # UI mockups and dashboard captures
├── src/
│   ├── automl_run.py              # FLAML AutoML optimization
│   ├── database.py                # SQLite inference logging
│   ├── evaluate.py                # Model evaluation and SHAP generation
│   ├── features.py                # Rolling metrics & rate-of-change
│   ├── preprocess.py              # RUL calculation and scaling
│   └── train.py                   # Core MLflow training pipelines
├── tests/                         # Comprehensive pytest suites
├── .gitignore                     # Git ignore file
├── requirements.txt               # Project dependencies
├── run_pipeline.py                # End-to-end Master Orchestrator
└── setup_project.py               # Directory initialization script
```

## 🛠️ Installation

1. Clone the repository and navigate into the project directory.
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚦 Usage

### 1. Run the Full Pipeline
To execute the entire lifecycle—from raw data ingestion, feature engineering, AutoML model optimization, and SHAP generation, all the way to database logging:
```bash
python run_pipeline.py
```

### 2. Launch the Dashboard
Once the pipeline has completed, spin up the interactive Streamlit UI to visualize the results:
```bash
streamlit run app/app.py
```
*Navigate to `http://localhost:8501` in your browser.*

## 🧪 Testing

This project utilizes `pytest` to guarantee data integrity and architectural stability. To execute the automated test suites for the Training Pipeline, AutoML integrations, and Database CRUD operations, simply run:
```bash
pytest tests/
```
