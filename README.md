# Coral Reef Bleaching Risk Classifier (SMOTE + MLP + Flask)

An end-to-end machine learning web application that predicts coral reef bleaching risk from NOAA environmental and human-stressor survey data. Built to solve a severe **35:1 class imbalance** without data leakage, the project compares an unresampled baseline Multi-Layer Perceptron (MLP) against a `StandardScaler + SMOTE + MLP` pipeline and deploys the lightweight inference pipeline via Flask.

---

## Problem Statement & The Accuracy Paradox

In the cleaned `NOAA_int.csv` dataset (**9,111 records**), bleaching events represent only **2.8%** of observations:

* **Non-Bleaching (`0`):** 8,856 records (97.2%)
* **Bleaching (`1`):** 255 records (2.8%)

Without resampling, a standard MLP achieves **97% accuracy** and **0.96 Weighted F1** simply by predicting `Non-Bleaching` for every sample—resulting in **0% recall (0 / 51)** on actual bleaching events. To address this, the training pipeline applies **SMOTE strictly inside training folds** and evaluates performance using **Class 1 Recall, Macro F1, and ROC-AUC**.

---

## Model Architecture & Pipeline

1. **Data Cleaning & Stratified Splitting (`accuracy.py`)**
   * Removes `NaN` and infinite values across the 9 numeric predictors and target column (`Bleaching`).
   * Uses a stratified 80/20 train/test split (`stratify=y`) so the held-out test set preserves the real-world 97.2% / 2.8% class ratio.
2. **Leakage-Free Training Pipeline (`imblearn.pipeline.Pipeline`)**
   * `StandardScaler()` standardizes continuous depth and ordinal stressor features before distance-based oversampling.
   * `SMOTE(random_state=42)` balances the minority class strictly inside each training fold during **5-fold `StratifiedKFold` cross-validation** and final training.
   * `MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=False, random_state=42)` models non-linear feature interactions.
3. **Production Inference Export (`prediction-model.pkl`)**
   * Extracts only the fitted `StandardScaler` and `MLPClassifier` into a pure `scikit-learn` `Pipeline` so the Flask app runs without requiring `imbalanced-learn` at inference time.

---

## Evaluation Results

### Baseline vs. SMOTE + MLP Comparison

| Metric | Baseline MLP (No SMOTE) | SMOTE + MLP (5-Fold Stratified CV) | SMOTE + MLP (Held-Out Test) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.97 | 0.8559 $\pm$ 0.0152 | 0.8404 |
| **Weighted F1** | 0.96 | 0.8998 $\pm$ 0.0090 | 0.8911 |
| **Macro F1** | 0.49 | 0.5411 $\pm$ 0.0122 | 0.5459 |
| **ROC-AUC** | — | 0.8380 $\pm$ 0.0244 | **0.8411** |
| **Bleaching (Class 1) Recall** | **0.00** (0 / 51) | — | **0.63** (32 / 51) |
| **Bleaching (Class 1) Precision** | 0.00 | — | 0.11 (32 / 304) |
| **Non-Bleaching (Class 0) Precision** | 0.97 | — | 0.99 (1,500 / 1,519) |
| **Non-Bleaching (Class 0) Recall** | 1.00 | — | 0.85 (1,500 / 1,772) |

### Key Diagnostic Findings

* **Generalization:** Held-out test metrics (`0.8404` accuracy, `0.8911` Weighted F1, `0.5459` Macro F1, `0.8411` ROC-AUC) align closely with 5-fold CV, confirming no data leakage.
* **Confusion Matrix (1,823 Test Samples):** `1,500` True Negatives, `32` True Positives, `19` False Negatives, and `272` False Positives.
* **Learning Curve:** Training Weighted F1 (SMOTE) and Validation Weighted F1 (original distribution) converge smoothly over 100 epochs (~0.908 vs. ~0.877) without diverging.
* **Feature Interactions:** High-risk bleaching cases typically combine shallower reef depths (`6–11` m) with co-occurring acute stressors (`Storms = 1`, `HumanImpact = 2–3`, `Dynamite = 2–3`, `Poison = 1–2`, `Sewage = 1`), whereas deeper reefs (`16–20` m) with isolated stressors map to non-bleaching patterns.

---

## Input Features & Valid Ranges

| Feature | Form Field | Scale / Range | Description |
| :--- | :---: | :---: | :--- |
| `Depth` | `de` | `0.5` – `23.0` | Reef depth in meters |
| `Storms` | `st` | `0` – `1` | Storm impact (`0` = No, `1` = Yes) |
| `HumanImpact` | `hu` | `0` – `3` | Overall human impact (`0` = None to `3` = High) |
| `Siltation` | `si` | `0` – `3` | Siltation frequency (`0` = Never to `3` = Always) |
| `Dynamite` | `dy` | `0` – `3` | Dynamite fishing (`0` = None to `3` = High) |
| `Poison` | `po` | `0` – `3` | Poison fishing (`0` = None to `3` = High) |
| `Sewage` | `se` | `0` – `3` | Sewage pollution (`0` = None to `3` = High) |
| `Industrial` | `in` | `0` – `3` | Industrial pollution (`0` = None to `3` = High) |
| `Commercial` | `co` | `0` – `3` | Commercial fishing (`0` = None to `3` = High) |

---

## Project Structure

```text
.
├── accuracy.py               # Data cleaning, 5-fold CV, SMOTE + MLP training, plots & model export
├── app.py                    # Flask inference server with configurable probability threshold
├── prediction-model.pkl      # Exported scikit-learn Pipeline (StandardScaler + MLPClassifier)
├── NOAA_int.csv              # NOAA coral reef survey dataset
├── requirements.txt          # Python dependencies
└── templates/
    └── index.html            # Range-validated web UI with one-click sample bleaching input
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Train & Export the Model
```bash
python accuracy.py
```
This runs the baseline comparison, 5-fold stratified cross-validation, diagnostic plots, and writes `prediction-model.pkl`.

### 3. Run the Flask Web App
```bash


## Future Improvements

* Benchmark gradient-boosted trees (**XGBoost / LightGBM**) with class weighting against the MLP.
* Integrate **sea-surface temperature (SST) anomalies** and degree heating weeks (DHW) to improve Class 1 precision alongside local stressor ratings.
* Score `permutation_importance` with `roc_auc` for threshold-independent feature attribution under severe class imbalance.
