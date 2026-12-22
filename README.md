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

## Input Features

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

## Final Model Selection

As a result of model comparison, the Random Forest model has been chosen as the final model due to its better performance in terms of the Average Precision score out of all three models.

| Model                  | Average Precision |
|------------------------|---:|
| Dummy Classifier       | 0.034 |
| Logistic Regression    | 0.382 |
| Random Forest         | 0.772 |

Model Evaluation

On the test data the Random Forest model has the following performance for a threshold of 0.2:

The model was able to achieve the following scores:

| Metrics | Score |
|---|---:|
| Accuracy | 97.20% |
| Precision | 56.38% |
| Recall | 77.94% |
| F1-Score | 65.43% |

## Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1891 | 41 |
| Actual Failure | 15 | 53 |

The Random Forest classifier identifies 53 of the 68 machine failures in the test dataset.

A threshold of 0.2 has been chosen in order to detect as many machine failures as possible, accepting some of them as false positives.

## Project Workflow

This project was completed by using the following process:

1. Data gathering for AI4I 2020 Predictive Maintenance dataset.
2. Data exploration and verification for missing and duplicate values.
3. Selection of necessary features and target.
4. Data preprocessing through encoding and scaling.
5. Data splitting into train and test datasets.
6. Model creation for Dummy Classifier, Logistic Regression, and Random Forest algorithms.
7. Model evaluation based on various metrics.
8. Selection of threshold value 0.2 to enhance failure detection accuracy.
9. Saving the selected model through Joblib library.
10. Testing the saved model with new machine data to predict the results.

## Prediction Output

The application has two possible outputs:

- **Normal Machine:** Probability of failure < 0.2.
- **Machine Failure:** Probability of failure >= 0.2.

Installation and Usage

## Requirements

Requirements To operate the above, you will need the following.

- Python 3
- Google Colab or Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Installation

Install the required Python libraries using:

```bash
pip install -r requirements.txt
```

## How to Run the Project

1. Either download or clone this repository from GitHub.
2. Open the Google Colab notebook.
3. Upload the predictive maintenance dataset.
4. Run the notebook cells in order.
5. Train the machine learning model.
6. Evaluate the model performance.
7. Load the persisted model and supply some machine data to make a prediction.
8. Open the deployed web application to test predictions interactively.

## GitHub Repository

All the project files are in this repository.

## Sample Prediction

The trained Random Forest model can predict possible machine failures using new machine operating values.

### Sample Input

| Feature | Value |
|---|---:|
| Type | M |
| Air temperature | 300.0 |
| Process temperature | 310.0 |
| Rotational speed | 1500 |
| Torque | 40.0 |
| Tool wear | 100 |

## Sample Output

```text
Failure Probability: 0.0%
Machine Prediction: Normal Machine
```

The model calculates the probability of machine failure and compares it with the selected threshold of 0.2.

If the probability is below 0.2, the result is Normal Machine. Otherwise, the result is Machine Failure.

**Note:** This is an example prediction from the project model. It does not guarantee the actual condition of a real industrial machine.

## Future Enhancements

The project can be improved in the future by adding the following features:

- **Real-Time Monitoring:** Connect IoT sensors to collect machine data continuously.
- **Real-World Data:** Train and test the model using data from actual industrial machines.
- **Advanced Models:** Explore deep learning techniques to improve prediction performance.
- **Dashboard Development:** Create a user-friendly dashboard to display machine conditions and predictions.
- **Alert System:** Send notifications when the model identifies a possible machine failure.
- **Remaining Useful Life Prediction:** Estimate how long a machine can operate before maintenance may be required.

## Conclusion

The Predictive Maintenance System demonstrates how machine learning can be used to identify possible machine failures using machine operating data.

By comparing different machine learning models, we selected Random Forest as the final model. The system can support industries in identifying possible failures and planning maintenance activities.

This project helped us understand data preprocessing, model training, model evaluation, feature importance, and machine failure prediction.

## Project Results and Visualizations

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Feature Importance

![Feature Importance](feature_importance.png)

## Predictive Maintenance Dashboard Application

https://predictive-maintenance-system-hnudjbbbjt2ueihcsfyqmj.streamlit.app/






