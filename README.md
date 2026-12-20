# Triosuite AI Consultancy – Student Grade Prediction (Unit 15)

## Overview
Machine learning regression system built in **Microsoft Azure Machine Learning (Automated ML)** to predict secondary school final grades (`G3`) using the `student-mat.csv` dataset (`sdp:1`).

## Repository Contents
* `student-mat.csv` – Secondary school student performance dataset (395 records, 33 attributes).
* `scoring_file_v_2_0_0.py` – Azure AutoML Python inference script for real-time grade prediction.
* `conda_env_v_1_0_0.yml` – Conda environment dependencies required to run the scoring script.
* `model.pkl` – Serialized `VotingEnsemble` regression model exported from Azure ML Studio.

## Benchmark Results (v1.0 Baseline vs. v2.0 Enhanced)
* **Azure AutoML Experiment:** `joyful_calypso_3crzfkqvmp`
* **Winning Child Job:** `bold_lizard_p7rcgfyk` (`VotingEnsemble`)

| Metric | Baseline (v1.0 – ElasticNet) | Enhanced (v2.0 – VotingEnsemble) | Improvement |
| :--- | :--- | :--- | :--- |
| **Normalized RMSE (NRMSE)** | `0.10592` | **`0.09371`** | **-11.53% lower error** |
| **R2 Accuracy Score** | `~76.7%` | **`81.76%` (`0.8176`)** | **+5.06% variance explained** |
| **Mean Absolute Error (MAE)** | — | **`1.25` / 20 (`1.2529`)** | Accurate within ~1.25 points |
| **Root Mean Squared Error (RMSE)** | — | **`1.87` / 20 (`1.8743`)** | Low overall error spread |
| **Spearman Correlation** | — | **`0.9377` (93.77%)** | Strong ranking correlation |
| **Training Duration** | `39s` | `1m 8s` | Fast offline cloud training |
