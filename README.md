# Predictive-Maintenance-System
Machine Learning Based Predictive Maintenance System

## Project Introduction

Predictive Maintenance System is a machine learning project designed for predicting machine failures through machine operating data.

Unplanned failures in machines in industries are often an obstacle for production and result in higher maintenance costs. In order to solve this issue, our project involves machine learning to analyze machine status and detect machine failures.

We use the AI4I 2020 Predictive Maintenance dataset and train various machine learning algorithms in order to predict whether a machine is working normally or is expected to fail.

Random Forest algorithm is selected as the final one on the basis of comparison with other algorithms.

## Project Objectives

The primary aim of this project is to develop a machine learning system which would be able to detect possible machine failures.

## Project Features

- Analyses machine operating data to identify possible failures.
- Performs data cleaning and preprocessing.
- Uses feature encoding and scaling to prepare the data.
- Trains and compares three machine learning models.
- Uses Random Forest as the final prediction model.
- Evaluates model performance using accuracy, precision, recall, F1-score, and Average Precision.
- Uses a prediction threshold of 0.2 to improve failure detection.
- Saves the trained model for future predictions.
- Predicts whether a machine is normal or likely to experience failure.

## Technologies Used

The following tools and libraries were used to develop this project:

- **Python:** Main programming language.
- **Google Colab:** Used to write and execute the code.
- **Pandas:** Used for data handling and analysis.
- **NumPy:** Used for numerical operations.
- **Matplotlib:** Used to create graphs and visualizations.
- **Seaborn:** Used for data visualization.
- **Scikit-learn:** Used for preprocessing, model training, and evaluation.
- **Joblib:** Used to save and load the trained model.

## Dataset Details

This project uses the **AI4I 2020 Predictive Maintenance** dataset available through the UCI Machine Learning Repository.

- **Number of Rows:** 10,000
- **Number of Columns:** 12
- **Target Variable:** Machine Failure
- **Number of Normal Entries:** 9,661
- **Number of Failures:** 339

# Input Features

For training the machine learning model, six features were used:

1. Type
2. Air Temperature
3. Process Temperature
4. Rotational Speed
5. Torque
6. Tool Wear

Columns that corresponded to failure (TWF, HDF, PWF, OSF, and RNF) have been excluded from the list of features as they will create information leakage from the target variable.

**Reference:** [UCI Machine Learning Repository - AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020)

## Machine Learning Models

The following three machine learning models have been used for training in this project.

1. **Dummy Classifier**: The baseline model for understanding the prediction performance of a simple prediction technique.
2. **Logistic Regression**: For predicting machine failure using the selected features.
3. **Random Forest**: For improving the prediction performance using multiple decision trees.

### Final Model Selection

As a result of model comparison, the Random Forest model has been chosen as the final model due to its better performance in terms of the Average Precision score out of all three models.

| Model                  | Average Precision |
|------------------------|---:|
| Dummy Classifier       | 0.034 |
| Logistic Regression    | 0.382 |
| Random Forest         | 0.772 |



