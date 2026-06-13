
---

House Price Predictor

```markdown
# 🏠 House Price Prediction System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Ridge](https://img.shields.io/badge/Ridge-Regression-purple)
![R2](https://img.shields.io/badge/R²--Score-0.89-brightgreen)
![RMSE](https://img.shields.io/badge/RMSE-%2425%2C000-orange)

## 🎯 Problem Statement

Real estate pricing is complex with **non-linear relationships** between features. This project builds a regression model to predict house prices based on square footage, bedrooms, location, and age.

**Real-world application:** Zillow, Redfin, and real estate agents use similar models for property valuation.

## 📊 Dataset Characteristics

| Property | Value |
|----------|-------|
| Samples | 5,000 houses |
| Features | 9 variables |
| Price Range | $50,000 - $1,000,000 |
| Avg Price | $425,000 |

### Feature Engineering Highlights

```python
# Created interaction features
sqft_per_bedroom = sqft_living / (bedrooms + 1)
luxury_score = (bathrooms / bedrooms) * location_score

🏗️ Model Architecture
Raw Features (9) → Polynomial Features (degree 2) → Standard Scaling → Ridge Regression → Price Prediction
        ↓                      ↓                          ↓                  ↓                 ↓
    sqft, beds,        Non-linear terms           Zero mean,        Regularization      Final price
    baths, age          (45 features)             unit variance      prevents overfit

📈 Performance Metrics

Model	R² Score	RMSE	MAE	Overfitting Gap
Linear Regression	0.72	$45,000	$32,000	Large (0.15)
Ridge (Polynomial)	0.89	$25,000	$18,000	Minimal (0.03)
Lasso	0.85	$30,000	$22,000	Small (0.05)

Why Ridge won:

-Polynomial features capture non-linear patterns (sqft², sqft×location)

-L2 regularization prevents overfitting with 45 features

-Best balance of bias vs variance

🔍 Feature Importance (Polynomial Features)

Rank	Feature	Coefficient	Interpretation
1	sqft_living²	+2.3e-5	Diminishing returns on size
2	location_score × sqft	+185	Location amplifies size value
3	sqft_per_bedroom	+12,500	Space per bedroom matters
4	bathrooms × location	+8,200	Bathrooms worth more in good areas
5	luxury_score	+6,800	Combined luxury indicator

💻 Installation & Usage
Quick Start
# Clone repository
git clone https://github.com/YOUR-USERNAME/house-price-predictor.git
cd house-price-predictor

# Install dependencies
pip install -r requirements.txt

# Run model training
python real_estate_predictor.py

Expected Output
Dataset shape: (5000, 13)
Best parameters: {'poly__degree': 2, 'ridge__alpha': 1.0}
Best CV R² score: 0.8923

=== Model Performance ===
R² Score: 0.8912
RMSE: $24,847
MAE: $17,923

Sample prediction (2500 sqft, 3 bed, 2.5 bath, 5 years old, good location):
Predicted price: $487,234

📊 Visualizations Generated
1. eda_plots.png - 4-panel exploratory analysis

-Price distribution histogram

-Price vs square footage scatter plot

-Correlation heatmap

-Price by bedrooms boxplot

2. residual_analysis.png - Model diagnostics

-Residuals vs predicted plot (should be random)

-Residual distribution histogram (should be normal)

🛠️ Tech Stack Details
Data Processing:
  - Pandas: Data manipulation
  - NumPy: Numerical operations
  - Scikit-learn: ML pipeline

Models Tested:
  - Linear Regression (baseline)
  - Ridge Regression with Polynomial Features (chosen)
  - Lasso Regression (feature selection)
  - Gradient Boosting (experimental)

Visualization:
  - Matplotlib: Static plots
  - Seaborn: Statistical visualizations

🔬 Cross-Validation Results

Model	CV Mean	CV Std	Stability
Linear	0.71	0.08	Unstable
Ridge (deg=1)	0.73	0.06	Moderate
Ridge (deg=2)	0.89	0.02	Very Stable
Gradient Boost	0.88	0.04	Stable

🎓 Mathematical Foundation

Ridge Regression Loss Function
Loss = Σ(y_i - ŷ_i)² + λ Σ(β_j²)
         ↑               ↑
    MSE error      Penalty (L2)

Polynomial Features
Original: y = β₀ + β₁x₁ + β₂x₂
Polynomial (deg=2): y = β₀ + β₁x₁ + β₂x₂ + β₃x₁² + β₄x₂² + β₅x₁x₂

Why this matters: House prices don't scale linearly with size (3000 sqft isn't worth 3x a 1000 sqft house).

📚 What I Learned
1.Polynomial features capture real-world non-linearity (R² improved from 0.72 → 0.89)

2.Regularization prevents overfitting when adding complexity

3.Interaction terms (sqft × location) reveal how features work together

4.Residual analysis is crucial for model validation
