**# Predictive Maintenance**

**## Overview**

**Project: Predictive Maintenance**

**Model:** Random Forest

**Application:** Predict machine failures

**Library:** scikit-learn

This model analyses information provided by machine sensors to identify the probability that a machine will fail – and warn users of machines requiring maintenance.

**## Usage**

This model can be used to:

*Identify machines at risk of failing.

*Support decisions relating to carrying out maintenance on machines.

*As an example of employing Machine Learning to analyse machines and assist with maintenance.

**Note:** that model outputs should be regarded as indicative of machines at risk of failing – they are not definitive.

**DataSet**

AI4I 2020 Predictive Maintenance

There are a total of 10,000 records – comprising 9,661 ‘normal’ records and 339 ‘failure’ records.

Information relating to both normal and failed machines is provided.

**## Inputs**

Six variables are used as inputs to the model:

*Machine Type

*Air Temp

*Process Temp

*RPM

*Torque

*Tool Wear

Columns relating to failure were excluded to avoid ‘leaking’ information regarding the target variable.

**## Models**

Three models were analysed:

*Dummy Classifier

*Logistic Regression

*Random Forest

Random Forest was identified as providing the most favourable Average Precision.

**Model:** Random Forest

**Average Precision:** 0.772

**Cut-off:** 0.20

**## Model Evaluation**

*Accuracy 97.20%

*Precision 56.38%

*Recall 77.94%

*F1 65.43%

**## Confusion Matrix**

Predicted Normal Predicted Failure

*Actual Normal 1891 41

*Actual Failure 15 53

**## Feature Importance**

The most important variables recognised by the model are:

*Rotational Speed 0.3099

*Torque 0.2928

*Tool Wear 0.2004

*Air Temperature 0.1037

*Process Temperature 0.0732

*Machine type is less important.

**## Limitations**

*A test data-set was used to build this model.

*No link has been established with actual machine sensors.

*Both false positive and false negative model predictions will occur.

*This model should not be treated as a perfect tool to recognise when machines are going to fail.

*Furthermore, performance on actual machines within industry may differ from that shown using the test data-set.

**## Enhancements**

*Connect to real-time sensors.

*Monitor model performance.

*Acquire additional industrial data.

*Develop enhanced methods to recognise when machines are likely to fail.

*Provide automatic notifications regarding required maintenance.

*This work demonstrates how Machine Learning can be used to recognise the probability that machines will fail – based on their operating information.

*A Random Forest model has been created (achieving an Average Precision of 0.772) which could be further developed to create a useful Predictive Maintenance solution for industry.
