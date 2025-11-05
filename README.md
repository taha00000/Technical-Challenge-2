# COVID-19 Case Forecasting ML Pipeline

A lightweight machine learning pipeline for forecasting COVID-19 cases using the Our World in Data COVID-19 dataset.

## Predictive Task

**Case Forecasting**: Predict future COVID-19 cases (7-day ahead forecast) based on historical data, demographic features, and vaccination trends.

## Dataset

The pipeline uses the COVID-19 dataset from [Auxin-io/covid-19-data](https://github.com/Auxin-io/covid-19-data). The dataset is automatically downloaded from the repository when running the notebook.

## Project Structure

```
.
├── covid_ml_pipeline.ipynb    # Main Jupyter notebook with ML pipeline
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. Clone or download this project to your local machine.

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Start Jupyter Notebook:
```bash
jupyter notebook
```

4. Open `covid_ml_pipeline.ipynb` and run all cells.

## Pipeline Components

### 1. Data Loading and Exploration
- Loads the COVID-19 dataset from the GitHub repository
- Filters data for countries with good coverage (United States, United Kingdom, Germany, France, Italy)
- Explores dataset structure and missing values

### 2. Data Cleaning
- Converts date column to datetime format
- Handles missing values using forward-fill and median imputation
- Removes rows with critical missing data
- Selects relevant features for forecasting

### 3. Feature Engineering
- **Time-based features**: Year, month, day of week, day of year
- **Lag features**: Historical values at 1, 7, 14, and 30-day intervals
- **Rolling statistics**: Moving averages and standard deviations over 7, 14, and 30-day windows
- **Rate features**: Cases per million, vaccination rates
- **Growth rate features**: Percentage change in cases over time

### 4. Model Training
- **Random Forest Regressor**: Ensemble method with 100 trees, max depth 10
- **Gradient Boosting Regressor**: Sequential boosting with 100 estimators, learning rate 0.1
- Both models use random state for reproducibility

### 5. Model Evaluation
- **Metrics used**:
  - MAE (Mean Absolute Error)
  - MSE (Mean Squared Error)
  - RMSE (Root Mean Squared Error)
  - R² (Coefficient of Determination)
  - MAPE (Mean Absolute Percentage Error)
- Visualizations comparing predicted vs actual values
- Feature importance analysis

### 6. Model Explainability
- **SHAP (SHapley Additive exPlanations)**: Provides interpretable explanations for individual predictions
- Feature importance plots showing which features contribute most to predictions

## Reproducibility

The pipeline ensures reproducibility through:
- Fixed random seed (RANDOM_STATE = 42) for all random operations
- Time series-aware train-test split (80/20 split by date order)
- Saved model artifacts (`covid_forecast_model.pkl` and `feature_names.json`)

## Results

After running the notebook, you will see:
- Model performance metrics for both Random Forest and Gradient Boosting
- Visualization of predictions vs actual values
- Feature importance rankings
- SHAP values for model explainability

## Performance Considerations

- The pipeline uses a sample of countries for faster computation
- SHAP analysis uses a subset of test data (100 samples) for efficiency
- All models are trained with optimized hyperparameters for balance between performance and speed

## Dependencies

- pandas: Data manipulation and analysis
- numpy: Numerical computations
- scikit-learn: Machine learning models and evaluation metrics
- matplotlib: Plotting and visualization
- seaborn: Statistical data visualization
- shap: Model explainability
- joblib: Model serialization
- jupyter: Notebook environment

## Notes

- The dataset is large; initial loading may take a few moments
- SHAP value computation can take several minutes depending on your system
- Model predictions are saved automatically for future use

## License

This project uses the COVID-19 dataset from Our World in Data, which is licensed under Creative Commons BY 4.0.

