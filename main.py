
# ==========================================
# DIABETES PREDICTION USING MACHINE LEARNING
# Algorithm: Support Vector Machine (SVM)
# ==========================================

# 1. Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 2. Load Dataset

diabetes_dataset = pd.read_csv("data/diabetes.csv")

print("\n========== DATASET ==========")
print(diabetes_dataset.head())

print("\nDataset Shape:")
print(diabetes_dataset.shape)

# 3. Separate Features and Target

X = diabetes_dataset.drop(columns="Outcome")
Y = diabetes_dataset["Outcome"]

# 4. Replace Invalid Zero Values with Missing Values

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X[zero_columns] = X[zero_columns].replace(0, np.nan)

# 5. Split Dataset into Training and Testing Data

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 6. Create Machine Learning Pipeline

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(kernel="linear"))
])

# 7. Train the Model

model.fit(X_train, Y_train)

print("\nModel Training Completed Successfully!")

# 8. Prediction on Training Data

train_prediction = model.predict(X_train)

training_accuracy = accuracy_score(
    Y_train,
    train_prediction
)

print("\nTraining Accuracy:", training_accuracy * 100, "%")

# 9. Prediction on Testing Data

test_prediction = model.predict(X_test)

testing_accuracy = accuracy_score(
    Y_test,
    test_prediction
)

print("\nTesting Accuracy:", testing_accuracy * 100, "%")

# 10. Confusion Matrix

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(Y_test, test_prediction))

# 11. Classification Report

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(Y_test, test_prediction))

# 12. Predict Diabetes for New Person

print("\n========== DIABETES PREDICTION ==========")

input_data = (
    5,       # Pregnancies
    120,     # Glucose
    70,      # Blood Pressure
    25,      # Skin Thickness
    100,     # Insulin
    28.5,    # BMI
    0.5,     # Diabetes Pedigree Function
    35       # Age
)

input_array = np.asarray(input_data).reshape(1, -1)

prediction = model.predict(input_array)

if prediction[0] == 1:
    print("Model Prediction: Diabetes = Positive")
else:
    print("Model Prediction: Diabetes = Negative")

# 13. Show Accuracy Graph

plt.figure(figsize=(6, 4))

plt.bar(
    ["Training Accuracy", "Testing Accuracy"],
    [training_accuracy * 100, testing_accuracy * 100]
)

plt.ylabel("Accuracy (%)")
plt.title("Diabetes Prediction Model Accuracy")
plt.ylim(0, 100)

plt.show()

print("\n========== PROJECT COMPLETED ==========")
