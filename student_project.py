# student_project.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
import joblib

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
data = pd.read_csv("student_data.csv")
print("First 5 rows of data:\n", data.head())

# -----------------------------
# Step 2: Info & Stats
# -----------------------------
print("\nData Info:")
data.info()
print("\nSummary Statistics:\n", data.describe())

# -----------------------------
# Step 3: Check for Missing Values
# -----------------------------
print("\nMissing values:\n", data.isnull().sum())

# -----------------------------
# Step 4: Exploratory Data Analysis (EDA)
# -----------------------------
# Family education vs final grade
plt.figure(figsize=(6,4))
sns.boxplot(x='Medu', y='G3', data=data)
plt.title("Mother's Education vs Final Grade")
plt.show()

# Studytime vs G3
plt.figure(figsize=(6,4))
sns.boxplot(x='studytime', y='G3', data=data)
plt.title("Study Time vs Final Grade")
plt.show()

# Correlation heatmap for numeric columns only
numeric_data = data.select_dtypes(include='number')
plt.figure(figsize=(12,8))
sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Numeric Features)")
plt.show()

# -----------------------------
# Step 5: Target Variable (Classification Example)
# -----------------------------
data["Pass"] = data["G3"].apply(lambda x: 1 if x >= 10 else 0)
print("\nPass/Fail Counts:\n", data["Pass"].value_counts())

# -----------------------------
# Step 6: Drop G1 & G2 for realistic prediction
# -----------------------------
data = data.drop(['G1','G2'], axis=1)

# -----------------------------
# Step 7: Encode Categorical Features
# -----------------------------
categorical_cols = data.select_dtypes(include='object').columns
print("\nCategorical Columns:", list(categorical_cols))

# One-hot encoding
data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
print("\nData after encoding (first 5 rows):\n", data.head())

# -----------------------------
# Step 8: Split Features & Target
# -----------------------------
# Regression
X_reg = data.drop(['G3','Pass'], axis=1)
y_reg = data['G3']

# Classification
X_clf = data.drop(['G3','Pass'], axis=1)
y_clf = data['Pass']

# Train/Test split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

# -----------------------------
# Step 9: Train Random Forest Models
# -----------------------------
# Regression
reg_model = RandomForestRegressor(random_state=42)
reg_model.fit(X_train_reg, y_train_reg)

# Classification
clf_model = RandomForestClassifier(random_state=42)
clf_model.fit(X_train_clf, y_train_clf)

# -----------------------------
# Step 10: Evaluate Models
# -----------------------------
# Regression
y_pred_reg = reg_model.predict(X_test_reg)
rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
r2 = r2_score(y_test_reg, y_pred_reg)
print("\n--- Regression Metrics ---")
print("RMSE:", rmse)
print("R2 Score:", r2)

# Classification
y_pred_clf = clf_model.predict(X_test_clf)
print("\n--- Classification Metrics ---")
print("Accuracy:", accuracy_score(y_test_clf, y_pred_clf))
print(classification_report(y_test_clf, y_pred_clf))

# -----------------------------
# Step 11: Feature Importance (Regression)
# -----------------------------
feat_importances = pd.Series(reg_model.feature_importances_, index=X_reg.columns)
plt.figure(figsize=(8,6))
feat_importances.nlargest(10).plot(kind='barh')
plt.title("Top 10 Feature Importances (Regression)")
plt.show()

# -----------------------------
# Step 12: Save Regression Model
# -----------------------------
joblib.dump(reg_model, 'student_grade_model.pkl')
print("\nRegression model saved as 'student_grade_model.pkl'")
