# Multiple Linear Regression

A multiple linear regression model built on the **California Housing dataset** using scikit-learn.

## What it does

- Loads the California Housing dataset
- Splits data into training (67%) and test (33%) sets
- Standardizes features using `StandardScaler`
- Trains a `LinearRegression` model
- Evaluates performance using MSE, MAE, RMSE, R², and Adjusted R²

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

```bash
python multiple_regression.py
```

## Output

| Metric | Description |
|---|---|
| Coefficients | Weight of each feature |
| Intercept | Bias term |
| MSE | Mean Squared Error |
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of determination |
| Adjusted R² | R² adjusted for number of features |
