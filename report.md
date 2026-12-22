# Predictive Maintenance System — Technical and Business Report

## 1. Executive Summary 
* **Target User:** Factory Maintenance Supervisors
* **Core Decision:** Whether to schedule a preventive machine inspection prior to an unplanned breakdown.
* **KPI and Target:** Detect at least 75% of all machine failures (Recall ≥ 0.75), compared to 0% under a reactive baseline, while minimizing unnecessary maintenance inspections.
* **Recommendation:** Deploy the Random Forest Classifier with a calibrated 0.20 decision threshold alongside physics-based operating rules in the live Streamlit dashboard. On the 2,000-cycle hold-out test set, this system catches **77.94%** of failures (53 of 68), cutting estimated downtime by 271.0 hours and saving USD 246,200 **(72.4%)** compared to reactive maintenance.

---

## 2. Business Impact Quantification
To evaluate financial viability beyond technical metrics, model performance on the unseen test set (2,000 operational cycles; 68 actual failures) was translated into operational costs.

### Cost and Time Assumptions
* **Unplanned Machine Breakdown (False Negative):** USD 5,000 per incident (6.0 hours of lost production and emergency repair).
* **Planned Preventive Inspection (True Positive or False Positive):** USD 200 per inspection (0.5 hours of scheduled checkup).

### Financial and Downtime Comparison (Hold-Out Test Set)

| Maintenance Strategy | Breakdown and Inspection Math | Total Cost (USD) | Downtime Lost |
| :--- | :--- | ---: | ---: |
| Reactive Baseline (Dummy / No Model) | 68 missed failures × $5,000 | $340,000 | 408.0 hours |
| Default ML Threshold (0.50) | (39 missed × $5,000) + (32 checkups × $200) | $201,400 | 250.0 hours |
| Recommended Model (Threshold 0.20) | (15 missed × $5,000) + (94 checkups × $200) | $93,800 | 137.0 hours |
| Net Business Impact (vs. Baseline) | $340,000 − $93,800 | +$246,200 saved (72.4%) | 271.0 hours saved |

* **Cost Asymmetry Rationale:** A False Positive (41 cases) costs $200 in unnecessary inspection time, whereas a False Negative (15 cases) costs $5,000—a 25:1 cost asymmetry that directly justifies lowering the alert threshold from 0.50 to 0.20.

---

## 3. Data Sourcing, Quality and Exploratory Data Analysis (EDA)
* **Source and License:** [AI4I 2020 Predictive Maintenance Dataset](https://uci.edu) via the UCI Machine Learning Repository, licensed under CC BY 4.0.
* **Dataset Dimensions & Integrity:** 10,000 rows and 12 columns. Data quality checks confirmed 0 missing values and 0 duplicate rows.
* **Class Imbalance:** Exactly 339 records (3.39%) represent machine failures (Machine failure = 1), while 9,661 records (96.61%) represent normal operation (0). Because accuracy is misleading on imbalanced data, Average Precision (PR-AUC) and Recall were selected as primary evaluation metrics.
* **Target Leakage Prevention:** Five failure sub-type columns (TWF - Tool Wear Failure, HDF - Heat Dissipation Failure, PWF - Power Failure, OSF - Overstrain Failure, and RNF - Random Failure) were strictly excluded from model inputs because they directly encode post-failure diagnostics.

### Key EDA Insights
1. **Torque and Rotational Speed:** Failed cycles cluster at extreme torque values (above 50 Nm) and either very low or very high rotational speeds, reflecting mechanical overstrain and power overload limits.
2. **Tool Wear:** Failure frequency rises sharply once tool wear exceeds 200 minutes, particularly on L-type (Low quality) machine variants.
3. **Temperature Differential:** When Process temperature and Air temperature converge (difference < 8.6 K), heat dissipation failures spike.

---

## 4. Feature Engineering and Preprocessing Pipeline
To prevent data leakage, all transformations were encapsulated inside a scikit-learn Pipeline and ColumnTransformer, fitted exclusively on the training partition:

1. **Selected Raw Features (6):**
   * **Categorical:** Type (L, M, H product quality variants) encoded via OneHotEncoder(handle_unknown='ignore').
   * **Numerical:** Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min] scaled via StandardScaler().
2. **Domain Physics Checks (Integrated in MVP Dashboard):**
   * Heat Dissipation (ΔT): Process Temperature − Air Temperature (flags risk below 8.6 K).
   * Mechanical Power (P): Torque × (Rotational Speed × 2π / 60) (flags power overload outside 3,500 W – 9,000 W).
   * Overstrain (OS): Torque × Tool Wear (flags risk above 11,000–13,000 Nm·min depending on machine Type).

---

## 5. Modelling and Validation Strategy 

### Splitting Strategy (Leakage-Free)
1. **Stratified Train/Test Split:** The 10,000 records were split 80% Train (8,000 rows; 271 failures) and 20% Hold-Out Test (2,000 rows; 68 failures) using stratify=y and random_state=42 to preserve the exact 3.39% failure rate.
2. **Validation Split for Threshold Tuning:** The 8,000-row training set was further divided into 80% Sub-Train (6,400 rows; 217 failures) and 20% Validation (1,600 rows; 54 failures) to select the optimal classification threshold without touching the hold-out test set.

### Model Comparison (8,000 Train / 2,000 Test Split)
Three models were trained using class_weight='balanced' where applicable to address class imbalance:

| Model | Role | Average Precision (PR-AUC) | Notes |
| :--- | :--- | ---: | :--- |
| Dummy Classifier (most_frequent) | Naive Baseline | 0.034 | Predicts all machines normal; 0% failure recall. |
| Logistic Regression (max_iter=1000) | Linear Baseline | 0.382 | Captures linear trends but struggles with non-linear power/torque boundaries. |
| Random Forest (n_estimators=200) | Selected Model | 0.772 | Best PR-AUC; captures non-linear interactions between speed, torque, and wear. |

### Threshold Optimization (1,600-Row Validation Set)

| Decision Threshold | Precision | Recall | F1-Score | Selection Rationale |
| :---: | ---: | ---: | ---: | :--- |
| 0.10 | 0.365 | 0.852 | 0.511 | Too many false alarms for maintenance staff. |
| 0.20 (Chosen) | 0.533 | 0.741 | 0.620 | Closest to the ≥ 75% recall target on validation (74.07%; 77.94% on test) while keeping precision above 50%. |
| 0.30 | 0.688 | 0.611 | 0.647 | Misses nearly 40% of breakdowns. |
| 0.50 (Default) | 0.852 | 0.426 | 0.568 | Unacceptable breakdown cost (misses 57% of failures). |

### Final Hold-Out Test Set Results (2,000 Rows at Threshold = 0.20)
* Accuracy: 97.20% (1,944 of 2,000 correct)
* Precision: 56.38% (53 of 94 predicted failures actual)
* Recall: 77.94% (53 of 68 actual failures detected)
* F1-Score: 65.43%

| Actual \ Predicted | Predicted Normal (0) | Predicted Failure (1) |
| :--- | ---: | ---: |
| Actual Normal (0) | 1,891 (True Negative) | 41 (False Positive) |
| Actual Failure (1) | 15 (False Negative) | 53 (True Positive) |

---

## 6. Explainability and Responsible AI
* **Global Explainability:** Gini feature importance from the Random Forest classifier confirms that Rotational Speed (30.99%), Torque (29.28%), and Tool Wear (20.04%) account for 80.31% of total predictive power, aligning with mechanical engineering failure modes.
  
* **Local Explainability (Streamlit MVP):** For every individual machine reading entered into the dashboard, the app displays the exact failure probability alongside four transparent deterministic physics indicators (Heat dissipation, Power, Overstrain, and Tool wear) and an interactive Torque-vs-Speed operating zone chart so supervisors understand why an alert triggered.
 
* **Fairness, Privacy & Ethics:** The dataset contains purely synthetic industrial telemetry with zero personally identifiable information (PII). To prevent operational bias across equipment tiers (L, M, H), threshold calibration was verified to ensure L-type machines—which carry tighter overstrain tolerances—receive timely alerts.
  
* **Human-in-the-Loop Safeguard:** The application explicitly surfaces a disclaimer noting that predictions are probabilistic estimates to assist, not replace, certified maintenance technicians.

---

## 7. Operational Requirement Pivot and Threshold Recalibration
* **Change Request:** During the Week 4 review, the client shifted the operational priority from default accuracy/F1 optimization to minimizing missed catastrophic breakdowns (requiring Recall ≥ 75%) under a 25:1 breakdown-to-inspection cost ratio, while keeping the model interpretable for floor supervisors.
* **Impact Sizing:** At the default 0.50 threshold, Recall was only 42.6%, resulting in $201,400 in test-set maintenance costs.
* **Action & Re-Plan:**
  1. Created a dedicated validation split (X_val) to sweep probability thresholds (0.10 to 0.50) and selected 0.20, boosting test Recall to 77.94% and saving $107,600 over the default threshold.
  2. Persisted both the trained pipeline and the 0.20 threshold together inside final_predictive_maintenance_model.pkl.
  3. Added deterministic physics check cards and preset failure scenarios (Overheating, Power overload, Overstrain, Worn tool) to app.py for immediate supervisor verification.

---

## 8. Limitations & Future Roadmap
1. **Synthetic Data Constraints:** AI4I 2020 simulates steady-state cycles; real-world factory deployment requires fine-tuning on historical plant sensor logs and vibration spectra.
2. **Binary Classification vs. RUL:** The current model predicts failure risk within the current operating window rather than estimating Remaining Useful Life (RUL) in hours.
3. **Future Enhancements:** Integrate live IoT sensor streaming (MQTT/OPC-UA) for continuous monitoring, add automated batch CSV scoring and early-warning alerts for shift handovers, and expand to Remaining Useful Life (RUL) prediction.
