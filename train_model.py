
# =====================================
# DIABETES PREDICTION - MODEL TRAINING
# =====================================

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset
data = pd.read_csv("data/diabetes.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# 2. Separate Input and Output
X = data.drop(columns="Outcome")
Y = data["Outcome"]

# 3. Replace Invalid Zero Values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X[zero_columns] = X[zero_columns].replace(0, np.nan)

# 4. Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)

# 5. Create Machine Learning Model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(kernel="linear"))
])

# 6. Train Model
model.fit(X_train, Y_train)

print("\nModel Training Completed!")

# 7. Test Model
Y_prediction = model.predict(X_test)

accuracy = accuracy_score(Y_test, Y_prediction)

print("\nTesting Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(Y_test, Y_prediction))

# 8. Save Model
joblib.dump(model, "diabetes_model.pkl")

print("\nModel Saved Successfully!")
print("File Name: diabetes_model.pkl")
