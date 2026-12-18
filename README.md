# Diabetes Prediction System

A Machine Learning based Diabetes Prediction System built using Python and Support Vector Machine (SVM). This project predicts whether a person is likely to have diabetes based on medical input parameters.

## About the Project

The Diabetes Prediction System is a beginner-friendly Machine Learning project that uses the PIMA Indians Diabetes Dataset to train a classification model.

It also provides a graphical user interface (GUI) where users can enter patient details and get a prediction.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- CustomTkinter
- Joblib

## Machine Learning Algorithm

**Support Vector Machine (SVM)** with a Linear Kernel.

## Dataset Features

The model uses these 8 input features:

1. Pregnancies
2. Glucose
3. Blood Pressure
4. Skin Thickness
5. Insulin
6. BMI
7. Diabetes Pedigree Function
8. Age

**Target Variable:** Outcome (0 = Non-Diabetic, 1 = Diabetic)

## Project Workflow

1. Load and explore the dataset.
2. Separate input features and target variable.
3. Handle missing values using median imputation.
4. Split the dataset into training and testing sets.
5. Scale features using StandardScaler.
6. Train the SVM classification model.
7. Evaluate model performance.
8. Save the trained model using Joblib.
9. Use the trained model in the GUI application.

## Features

- User-friendly graphical interface.
- Diabetes prediction using trained ML model.
- Positive and negative prediction results.
- Patient prediction history.
- Search prediction history by patient name.
- Delete individual or all history records.

## Installation

Clone the repository:

```bash
git clone https://github.com/moradiyadharm/Diabetes-Prediction-System.git
```

Navigate to the project folder:

```bash
cd Diabetes-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

First, train the model:

```bash
python train_model.py
```

Then launch the application:

```bash
python app.py
```
## Application Screenshots

### Main Prediction Screen
![Main Screen](screenshots/main-screen.png)

### Prediction History Screen
![History Screen](screenshots/history-screen.png)

## Disclaimer

This project is developed for educational and learning purposes only. It is not a medical diagnostic tool and should not be used as a substitute for professional medical advice.

## Author

**Dharm Moradiya**

GitHub: [moradiyadharm](https://github.com/moradiyadharm)