# Multi-Model Prediction App

## Overview

This project is a Streamlit-based web application that allows users to make predictions using multiple machine learning algorithms. The application supports both **Classification** and **Regression** problems through a simple and interactive interface.

## Features

* Select the problem type (Classification or Regression)
* Choose a machine learning algorithm
* Enter input values
* Get prediction results instantly

## Classification Models

* Logistic Regression
* Decision Tree
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)
* Naive Bayes

**Dataset:** Employee Attrition

## Regression Models

* Linear Regression
* Decision Tree Regressor
* Support Vector Regressor (SVR)
* K-Nearest Neighbors Regressor (KNN)

**Dataset:** Insurance Cost Prediction

## Technologies Used

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* Joblib

## Project Structure

```
├── app.py
├── logistic_regression.pkl
├── decision_tree_classifier.pkl
├── svm_classifier.pkl
├── knn_classifier.pkl
├── naive_bayes.pkl
├── linear_regression.pkl
├── decision_tree_regressor.pkl
├── svr_regressor.pkl
├── knn_regressor.pkl
├── classification_scaler.pkl
├── classification_columns.pkl
├── regression_columns.pkl
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```
git clone <repository-link>
```

2. Install the required libraries:

```
pip install -r requirements.txt
```

3. Run the Streamlit application:

```
streamlit run app.py
```

## How to Use

1. Select **Classification** or **Regression**.
2. Choose one of the available machine learning algorithms.
3. Enter the required input values.
4. Click the **Predict** button to view the prediction.

## Author

**Vaishnavi Gujare**
