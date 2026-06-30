# 🏡 Gradient Boosting Regression using California Housing Dataset

## 📌 Project Overview

This project demonstrates the implementation of **Gradient Boosting Regression** using the **California Housing Dataset** from Scikit-learn. The notebook covers the complete machine learning workflow, including:

- Data Loading
- Data Preprocessing
- Train-Test Split
- Model Training
- Prediction
- Model Evaluation
- Hyperparameter Analysis
- Feature Importance
- Visualization

---

# 📂 Dataset

**Dataset:** California Housing Dataset

The dataset contains information collected from California districts, such as:

- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Households
- Latitude
- Longitude
- Ocean Proximity

### 🎯 Target Variable

```
Median House Value
```

---

# 📚 Libraries Used

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
```

---

# 📥 Data Loading

The California Housing Dataset is loaded using:

```python
fetch_california_housing(as_frame=True)
```

If the dataset cannot be downloaded, a backup CSV file is used automatically.

---

# 🔧 Data Preprocessing

The dataset contains a categorical feature:

```
ocean_proximity
```

This feature is converted into numerical values using **One-Hot Encoding**.

```python
X = pd.get_dummies(
    X,
    columns=['ocean_proximity'],
    drop_first=True
)
```

### Why use `drop_first=True`?

It removes one dummy column to avoid the **Dummy Variable Trap**, reducing multicollinearity and redundant features.

---

# ✂️ Train-Test Split

The dataset is divided into:

- **80% Training Data**
- **20% Testing Data**

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Why use `random_state=42`?

It ensures the same data split every time the program runs, making the results reproducible.

---

# 🤖 Model Training

Gradient Boosting Regressor is initialized with the following parameters:

```python
gbr = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
```

The model is trained using:

```python
gbr.fit(X_train, y_train)
```

---

# ⚙️ Hyperparameters Explained

## 1. n_estimators

```
n_estimators = 100
```

Number of decision trees used in boosting.

- More trees → Better learning
- Too many trees → Overfitting and slower training

---

## 2. learning_rate

```
learning_rate = 0.1
```

Controls how much each tree contributes to the final prediction.

Small learning rate:

- Slower learning
- Better generalization

Large learning rate:

- Faster learning
- Higher risk of overfitting

---

## 3. max_depth

```
max_depth = 3
```

Maximum depth of each decision tree.

Small depth:

- Prevents overfitting
- Simpler trees

Large depth:

- Learns complex patterns
- May memorize noise

---

## 4. random_state

```
random_state = 42
```

Ensures reproducible results by fixing the randomness during training.

---

# 📈 Prediction

Predictions are generated using:

```python
y_pred = gbr.predict(X_test)
```

The model predicts house prices based on the learned patterns.

---

# 📊 Model Evaluation

Two evaluation metrics are used.

## Mean Squared Error (MSE)

```python
mse = mean_squared_error(y_test, y_pred)
```

Measures the average squared difference between actual and predicted values.

**Lower MSE indicates better performance.**

---

## R² Score

```python
r2 = r2_score(y_test, y_pred)
```

Measures how well the model explains the variance in the target variable.

Range:

```
0 → Poor

1 → Perfect
```

Example:

```
R² = 0.76
```

This means the model explains approximately **76%** of the variation in house prices.

---

# 📉 Actual vs Predicted Visualization

```python
plt.scatter(y_test, y_pred)
```

### Interpretation

- Each point represents one prediction.
- The dashed diagonal line represents perfect predictions.
- Points closer to the line indicate better accuracy.

---

# 📊 Effect of Learning Rate

The following learning rates were tested:

```
0.01
0.05
0.1
0.2
0.8
```

### Observation

| Learning Rate | Result |
|---------------|--------|
| Very Small | Slow learning, requires more trees |
| 0.1 | Best balance between bias and variance |
| Large | Faster learning but may overfit |

---

# 🌳 Effect of Tree Depth

The following depths were tested:

```
1
2
3
4
7
```

### Observation

| Tree Depth | Result |
|------------|--------|
| 1 | Simple model with high bias |
| 2–3 | Best balance |
| 4 | More complex patterns |
| 7 | Higher risk of overfitting |

---

# ⭐ Feature Importance

Feature importance is obtained using:

```python
feature_importance = gbr.feature_importances_
```

The top important features are displayed using:

```python
importance_df.head(10)
```

### Why Feature Importance?

It helps identify which features contribute the most to predicting house prices.

---

# 📌 Advantages of Gradient Boosting

- High prediction accuracy
- Handles non-linear relationships
- Works well with structured/tabular data
- Provides feature importance
- Widely used in machine learning competitions
- Suitable for regression and classification tasks

---

# ⚠️ Limitations

- Slower training than Random Forest
- Sensitive to hyperparameters
- Can overfit if trees are too deep
- Sequential training limits parallelization
- Computationally expensive for very large datasets

---

# 🌍 Real-World Applications

Gradient Boosting is widely used in:

- 🏦 Credit Risk Prediction
- 💳 Fraud Detection
- 🏥 Medical Diagnosis
- 📈 Stock Market Prediction
- 🏠 House Price Prediction
- 📦 Demand Forecasting
- 🚚 Supply Chain Optimization
- 📊 Customer Churn Prediction
- 📉 Insurance Risk Assessment
- 🏆 Kaggle Competitions

---

# 📁 Project Workflow

```
Load Dataset
      │
      ▼
Inspect Data
      │
      ▼
One-Hot Encoding
      │
      ▼
Train-Test Split
      │
      ▼
Train Gradient Boosting Model
      │
      ▼
Generate Predictions
      │
      ▼
Evaluate Model (MSE & R²)
      │
      ▼
Analyze Learning Rate
      │
      ▼
Analyze Tree Depth
      │
      ▼
Feature Importance
      │
      ▼
Visualization
```

---

# 📌 Conclusion

This project demonstrates how Gradient Boosting Regression can effectively predict California house prices.

The implementation includes:

- Data preprocessing
- Model training
- Performance evaluation
- Hyperparameter tuning
- Feature importance analysis
- Visualization

Gradient Boosting is one of the most powerful ensemble learning algorithms for structured data and is widely used in real-world machine learning applications.

---

# 👨‍💻 Author

**Sazidhul Ahmed Sani**

Machine Learning | Data Science | Artificial Intelligence

---

# ⭐ If you found this project helpful, consider giving it a Star on GitHub!
