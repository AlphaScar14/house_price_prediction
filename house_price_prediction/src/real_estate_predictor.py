import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# Generating realistic synthetic data (since real estate data is large)
np.random.seed(42)
n_samples = 5000

# Features that affect house prices realistically
data = {
    'sqft_living': np.random.normal(2000, 500, n_samples).clip(500, 5000),
    'bedrooms': np.random.choice([1,2,3,4,5], n_samples, p=[0.05,0.2,0.5,0.2,0.05]),
    'bathrooms': np.random.uniform(1, 3.5, n_samples).round(1),
    'age': np.random.exponential(20, n_samples).clip(0, 100),
    'location_score': np.random.normal(5, 1.5, n_samples).clip(1, 10),
    'has_garage': np.random.choice([0,1], n_samples, p=[0.3,0.7]),
    'has_basement': np.random.choice([0,1], n_samples, p=[0.4,0.6]),
}

df = pd.DataFrame(data)

# Creating realistic price with non-linear relationships
df['price'] = (
    df['sqft_living'] * 150 +
    df['bedrooms'] * 15000 +
    df['bathrooms'] * 12000 +
    df['location_score'] * 25000 +
    df['has_garage'] * 8000 +
    df['has_basement'] * 6000 -
    df['age'] * 500 +
    np.random.normal(0, 25000, n_samples)
).clip(50000, 1000000)

# Adding interaction features manually
df['sqft_per_bedroom'] = df['sqft_living'] / (df['bedrooms'] + 1)
df['luxury_score'] = (df['bathrooms'] / df['bedrooms']) * df['location_score']

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# EDA
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Price distribution
axes[0,0].hist(df['price'], bins=50, edgecolor='black')
axes[0,0].set_title('House Price Distribution')
axes[0,0].set_xlabel('Price ($)')
axes[0,0].set_ylabel('Frequency')

# Price vs Sqft
axes[0,1].scatter(df['sqft_living'], df['price'], alpha=0.5)
axes[0,1].set_title('Price vs Square Footage')
axes[0,1].set_xlabel('Square Feet')
axes[0,1].set_ylabel('Price ($)')

# Correlation heatmap
numeric_cols = ['sqft_living', 'bedrooms', 'bathrooms', 'age', 'location_score', 
                'has_garage', 'has_basement', 'price', 'sqft_per_bedroom', 'luxury_score']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', ax=axes[1,0])
axes[1,0].set_title('Feature Correlations')

# Price by bedrooms
df.boxplot(column='price', by='bedrooms', ax=axes[1,1])
axes[1,1].set_title('Price Distribution by Bedrooms')
axes[1,1].set_xlabel('Bedrooms')
axes[1,1].set_ylabel('Price ($)')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=100)
print("\nEDA plots saved as 'eda_plots.png'")

# Preparing for modeling
feature_cols = ['sqft_living', 'bedrooms', 'bathrooms', 'age', 'location_score',
                'has_garage', 'has_basement', 'sqft_per_bedroom', 'luxury_score']

X = df[feature_cols]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Custom Ridge regression with polynomial features pipeline
pipeline = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=1.0))
])

# Hyperparameter tuning
param_grid = {
    'poly__degree': [1, 2],
    'ridge__alpha': [0.1, 1.0, 10.0]
}

grid_search = GridSearchCV(pipeline, param_grid, cv=5, 
                          scoring='r2', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best CV R² score: {grid_search.best_score_:.4f}")

# Evaluatation
y_pred = grid_search.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n=== Model Performance ===")
print(f"R² Score: {r2:.4f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"MAE: ${mae:,.2f}")

# Feature importance (from Ridge coefficients after transformation)
best_pipeline = grid_search.best_estimator_
feature_names = best_pipeline.named_steps['poly'].get_feature_names_out(feature_cols)
coefficients = best_pipeline.named_steps['ridge'].coef_

feature_importance = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coefficients
}).sort_values('coefficient', key=abs, ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Prediction function
def predict_price(sqft_living, bedrooms, bathrooms, age, location_score, has_garage, has_basement):
    """Predict house price based on features"""
    sqft_per_bedroom = sqft_living / (bedrooms + 1)
    luxury_score = (bathrooms / bedrooms) * location_score
    
    input_data = pd.DataFrame([[
        sqft_living, bedrooms, bathrooms, age, location_score,
        has_garage, has_basement, sqft_per_bedroom, luxury_score
    ]], columns=feature_cols)
    
    prediction = best_pipeline.predict(input_data)[0]
    return prediction

# Test prediction
test_price = predict_price(2500, 3, 2.5, 5, 8, 1, 1)
print(f"\nSample prediction (2500 sqft, 3 bed, 2.5 bath, 5 years old, good location):")
print(f"Predicted price: ${test_price:,.2f}")

# Saving model
import joblib
joblib.dump(grid_search.best_estimator_, 'house_price_model.pkl')
print("\nModel saved as 'house_price_model.pkl'")

# Residual analysis
residuals = y_test - y_pred
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.scatter(y_pred, residuals, alpha=0.5)
ax1.axhline(y=0, color='r', linestyle='--')
ax1.set_xlabel('Predicted Price ($)')
ax1.set_ylabel('Residuals ($)')
ax1.set_title('Residual Plot')

ax2.hist(residuals, bins=50, edgecolor='black')
ax2.set_xlabel('Residuals ($)')
ax2.set_ylabel('Frequency')
ax2.set_title('Residual Distribution')

plt.tight_layout()
plt.savefig('residual_analysis.png', dpi=100)
print("Residual plots saved as 'residual_analysis.png'")