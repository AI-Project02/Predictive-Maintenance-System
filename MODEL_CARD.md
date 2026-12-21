
# Model Card – Predictive Maintenance System

## 1. Model Overview

**Project Name:** Predictive Maintenance System

**Model Type:** Random Forest Classifier

**Task:** Machine Failure Prediction

**Framework:** Scikit-learn

This model predicts the possibility of machine failure using machine sensor measurements. It helps identify machines that may require maintenance.

## 2. Intended Use

The model is designed for:
- Predicting potential machine failures.
- Supporting preventive maintenance decisions.
- Demonstrating Machine Learning applications in industrial maintenance.

The predictions are intended as decision-support estimates, not guaranteed failure diagnoses.

## 3. Dataset Information

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Total Records:** 10,000

**Normal Records:** 9,661

**Failure Records:** 339

The dataset contains machine operating conditions and failure information.

## 4. Input Features

The model uses six input features:

1. Machine Type
2. Air Temperature
3. Process Temperature
4. Rotational Speed
5. Torque
6. Tool Wear

Failure-mode columns were excluded to avoid target leakage.

## 5. Model Development

The following models were evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest Classifier

Random Forest was selected as the final model based on its Average Precision score.

**Selected Model:** Random Forest

**Average Precision:** 0.772

**Decision Threshold:** 0.20

## 6. Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.20% |
| Precision | 56.38% |
| Recall | 77.94% |
| F1 Score | 65.43% |

### Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1891 | 41 |
| Actual Failure | 15 | 53 |

## 7. Feature Importance

The most important features identified by the model are:

| Feature | Importance |
|---|---:|
| Rotational Speed | 0.3099 |
| Torque | 0.2928 |
| Tool Wear | 0.2004 |
| Air Temperature | 0.1037 |
| Process Temperature | 0.0732 |

Machine Type has comparatively low importance.

## 8. Limitations

- The model was trained using a benchmark dataset.
- Real-time industrial sensor integration is not implemented.
- Predictions may contain false positives and false negatives.
- The model should not be treated as a guaranteed failure detection system.
- Performance on real industrial machines may differ from benchmark results.

## 9. Future Improvements

- Integration with real-time IoT sensors.
- Continuous model monitoring.
- More industrial training data.
- Improved failure prediction techniques.
- Automated maintenance alerts.

## 10. Conclusion

The Predictive Maintenance System demonstrates how Machine Learning can be used to estimate machine failure risk using operating-condition data.

The Random Forest model achieved an Average Precision score of 0.772 and provides a foundation for a future industrial predictive maintenance application.
