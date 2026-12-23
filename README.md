# Diabetes Hospital Readmission Prediction Using Machine Learning

Predicting whether a diabetic patient will be readmitted to hospital **within 30 days of discharge**, from 101,766 encounters in 130 US hospitals (1999-2008).

> **Academic project.** This is not a clinical or diagnostic tool, and the associations it shows do not prove causation.

**[Open the full notebook](notebooks/diabetes_analysis.ipynb)**: every step is explained, executed and commented.

## Key results

Test set of 19,867 encounters from 13,951 patients who never appear in training. Decision thresholds were tuned for F1 on training data only.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (always "no") | 0.886 | 0.000 | 0.000 | 0.000 | 0.500 | 0.114 |
| Logistic Regression | 0.724 | **0.200** | 0.474 | **0.281** | 0.664 | 0.213 |
| Decision Tree | 0.720 | 0.192 | 0.452 | 0.269 | 0.645 | 0.202 |
| Random Forest | 0.691 | 0.188 | **0.516** | 0.276 | **0.666** | **0.216** |

- **Accuracy is misleading here.** Always answering "no" scores 88.6% and finds no readmitted patient.
- **Random Forest was selected** by cross-validated ROC-AUC, but it is statistically tied with Logistic Regression (difference +0.003, 95% CI -0.002 to +0.008).
- **Performance is modest.** About one alert in five is correct. The model is better at ranking: the 10% highest-risk encounters have 2.2 times the average readmission rate.

![ROC and precision-recall curves](images/10_roc_pr_curves.png)

## Main findings

Early readmission follows 11.4% of encounters. The strongest signal is past hospital use: the rate rises from 8.6% with no inpatient visit in the previous year to 40.6% with six or more.

![Previous inpatient visits](images/05_previous_inpatient.png)

The model relies mostly on discharge destination and previous visits.

![SHAP summary](images/14_shap_summary.png)

## Methodology

1. **Population.** Encounters ending in death or hospice are excluded, since readmission is not a realistic outcome. This leaves 99,340 encounters.
2. **Exploration.** Rates with 95% confidence intervals, Spearman correlations, chi-squared and Mann-Whitney tests, always read with effect sizes.
3. **Preprocessing.** `weight` and `payer_code` are dropped, missing categories are kept explicit, and 700+ ICD-9 codes are grouped into clinical families.
4. **Feature engineering.** Total previous visits, number of diabetes drugs, number of dose changes, numeric age.
5. **Leakage control.** The train/test split and cross-validation are done **by patient**; scaling and encoding are fitted inside pipelines.
6. **Imbalance.** Balanced class weights, plus a threshold chosen from out-of-fold training predictions.
7. **Evaluation.** Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, patient-level bootstrap intervals, lift and subgroup checks.
8. **Interpretation.** Logistic coefficients, permutation importance and SHAP.

## Project structure

```
diabetes-readmission-analysis/
├── data/                 # downloaded automatically (see data/README.md)
├── notebooks/
│   └── diabetes_analysis.ipynb
├── images/               # the 14 figures
├── models/
│   ├── best_model.joblib # selected pipeline and its threshold
│   └── metrics.csv
├── README.md
└── requirements.txt
```

## Run it

Python 3.12 was used.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/diabetes_analysis.ipynb
```

The notebook downloads the data on first run. A full run took about 11 minutes on 4 CPU cores. All random steps use a fixed seed.

## Limitations

The data is old and US-only, lacks social factors and most clinical measurements, and does not separate planned from unplanned readmissions. Scores are not calibrated probabilities. External validation would be essential before any real use.

## Data

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository. [doi:10.24432/C5230J](https://doi.org/10.24432/C5230J). Licence: CC BY 4.0.

Diagnosis grouping adapted from Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates*. BioMed Research International, 781670.
