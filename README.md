# Medical Insurance Price Prediction

A clear, maintainable project that predicts medical insurance charges using a supervised machine learning approach (Linear Regression). The model estimates individual insurance costs from demographic and health-related features: age, sex, BMI, number of children, smoking status, and region.

This README explains the project goals, dataset, methodology, how to reproduce results, and how to extend the work in a professional, reproducible way.

Table of contents
- Project Overview
- Dataset
- Features
- Exploratory Data Analysis (EDA) — summary
- Data preprocessing
- Modeling and Evaluation
- Usage (reproduce / run)
- Project structure (recommended)
- Requirements
- Results & Interpretation
- How to improve / next steps
- License & Contact

Project overview
This repository provides an end-to-end example of a regression task for predicting medical insurance charges. The implementation is focused on clarity and reproducibility:
- Clean, documented code and notebook(s) for exploration.
- A simple baseline model using Ordinary Least Squares (Linear Regression).
- Instructions to train, evaluate, and export a model for inference.

Dataset
Typical dataset: `insurance.csv` (publicly available dataset widely used for insurance cost prediction).
Each row corresponds to an individual and includes:
- age: numeric
- sex: categorical (female, male)
- bmi: numeric (Body Mass Index)
- children: numeric (number of children/dependents)
- smoker: categorical (yes, no)
- region: categorical (northeast, northwest, southeast, southwest)
- charges: numeric (medical insurance charges — target variable)

If your dataset file is named differently, update the scripts/notebook accordingly.

Features
- age — numerical: strong predictor for medical costs.
- sex — categorical: encoded to numeric (binary) or one-hot depending on approach.
- bmi — numerical: can be used as-is or binned/standardized.
- children — numerical: integer counts.
- smoker — categorical: highly predictive (usually the most important feature).
- region — categorical: geographic indicator, generally one-hot encoded.

Exploratory Data Analysis (EDA) — summary
Recommended EDA steps performed in the notebook:
- Missing values check and handling.
- Distributions: histograms for numeric variables (age, bmi, charges).
- Categorical counts and target-group comparisons (e.g., smoker vs non-smoker charges).
- Correlation matrix and pairplots to inspect linear relationships.
- Outlier detection for BMI and charges.

Data preprocessing
Typical preprocessing pipeline:
1. Load CSV into pandas DataFrame.
2. Handle missing values (drop or impute if any).
3. Encode categorical variables:
   - sex, smoker as binary encoding
   - region as one-hot encoding (or target encoding)
4. Feature scaling:
   - StandardScaler for features like bmi and age if required by model pipeline.
5. Train / Test split (e.g., 80% train / 20% test) with a fixed random seed for reproducibility.
6. Optionally apply cross-validation.

Modeling and evaluation
- Baseline model: scikit-learn LinearRegression (Ordinary Least Squares).
- Optionally compare with Ridge/Lasso/DecisionTree/RandomForest for improvement.
- Evaluation metrics for regression:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R-squared (R²)

A typical evaluation workflow:
- Fit model on training set.
- Predict on test set.
- Compute MAE, RMSE, R² and log results.
- Use k-fold cross-validation (k=5 or 10) to estimate generalization performance.

Usage — reproduce locally
1. Clone repository
   ```bash
   git clone https://github.com/iammalik884/medical-insurance-cost-prediction_Linear_Regression.git
   cd medical-insurance-cost-prediction_Linear_Regression
   ```
2. Create a Python environment (recommended)
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux / macOS
   .venv\Scripts\activate      # Windows
   ```
3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```
   If no requirements.txt is available, typical packages:
   - pandas
   - numpy
   - scikit-learn
   - matplotlib
   - seaborn
   - joblib
4. Run the notebook or training script
   - Jupyter Notebook:
     ```bash
     jupyter notebook
     ```
     Open the main notebook (e.g., `notebooks/insurance_model.ipynb`) and run cells.
   - Python script (example):
     ```bash
     python src/train_model.py --data data/insurance.csv --output models/linear_regression.pkl
     ```

Predict using saved model (example)
```python
import joblib
import pandas as pd

model = joblib.load("models/linear_regression.pkl")

# Example single record (ensure same preprocessing as training)
record = pd.DataFrame([{
    "age": 40,
    "sex": "female",
    "bmi": 28.5,
    "children": 1,
    "smoker": "no",
    "region": "northwest"
}])

# Apply same preprocessing pipeline then:
predicted_charge = model.predict(record_processed)
print("Predicted annual insurance charge:", predicted_charge[0])
```

Project structure (recommended)
- data/
  - insurance.csv
- notebooks/
  - exploratory_analysis.ipynb
  - model_training.ipynb
- src/
  - data_processing.py
  - train_model.py
  - predict.py
- models/
  - linear_regression.pkl
- requirements.txt
- README.md

Results & interpretation
- Provide consolidated metrics (MAE, RMSE, R²) in the notebook or a results file.
- Interpret coefficients of the linear model to explain feature impacts (e.g., smoker positive coefficient → higher charges).
- Visualize residuals to verify assumptions and detect heteroscedasticity.

How to improve / next steps
- Try regularized linear models (Ridge, Lasso).
- Use tree-based models (RandomForest, XGBoost) for non-linear relationships.
- Feature engineering: interaction terms (e.g., age*bmi), BMI bins, or polynomial features.
- Hyperparameter tuning with GridSearchCV or RandomizedSearchCV.
- Calibrate and evaluate model fairness across sub-groups (e.g., by region or sex).
- Deploy as a simple REST API with FastAPI / Flask.

License & contact
- License: add a LICENSE file (e.g., MIT) if you want to open-source.
- Author / Contact: iammalik884 — update with an email or GitHub handle for questions.

Acknowledgements
- Public "insurance" dataset variants (e.g., from Kaggle) commonly used for tutorials.
- scikit-learn examples and documentation for pipelines and evaluation.

If you want, I can:
- Generate a ready-to-run requirements.txt for this repo.
- Create example train and predict scripts (src/train_model.py, src/predict.py).
- Add a model card explaining fairness, intended use, and limitations.

```
