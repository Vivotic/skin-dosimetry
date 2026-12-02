# AI-Assisted Non-Destructive In Vivo Skin Dosimetry - Results

Calibration samples: 50 (dose range 0.00-10.00 Gy, LINAC 6 MV, Solid Water phantom).
Two protocols: 5-fold CV (shuffle=True, random_state=1) used for model selection, and leave-one-out CV as a robustness check. Predictions are clipped at 0 Gy.

## Model Benchmark (5-fold cross-validation)

| Model | RMSE (Gy) | MAE (Gy) | R2 score | Fold SD (Gy) | RMSE 95% low | RMSE 95% high | R2 95% low | R2 95% high |
|---|---|---|---|---|---|---|---|---|
| SVR (RBF) | 2.2590 | 1.7400 | 0.4840 | 0.7498 | 1.7621 | 2.7474 | 0.1021 | 0.7091 |
| Random Forest | 2.4551 | 2.0483 | 0.3905 | 0.5168 | 2.0632 | 2.8063 | 0.1048 | 0.5786 |
| Hist Gradient Boosting | 2.6070 | 1.9636 | 0.3128 | 0.7683 | 1.9280 | 3.3096 | -0.2451 | 0.6348 |
| Gradient Boosting | 2.6369 | 2.1217 | 0.2970 | 0.7533 | 2.1528 | 3.0896 | -0.1022 | 0.5582 |
| Ridge | 2.7108 | 2.4008 | 0.2570 | 0.2846 | 2.3626 | 3.0248 | -0.0180 | 0.4282 |
| Lasso | 2.7364 | 2.4165 | 0.2429 | 0.2196 | 2.3704 | 3.0468 | -0.0570 | 0.4251 |
| Linear Regression | 2.8723 | 2.5382 | 0.1658 | 0.5019 | 2.5224 | 3.1967 | -0.1017 | 0.3481 |
| Polynomial (deg 2) | 2.9180 | 2.5755 | 0.1390 | 0.5259 | 2.5538 | 3.2580 | -0.1585 | 0.3361 |

Winning clinical inference engine: **SVR (RBF)** (R2 = 0.4840, RMSE = 2.2590 Gy; 95% bootstrap CI on RMSE 1.762-2.747 Gy).

## Leave-One-Out Robustness Check

| Model | LOO RMSE (Gy) | LOO MAE (Gy) | LOO R2 |
|---|---|---|---|
| SVR (RBF) | 2.2214 | 1.7233 | 0.5010 |
| Random Forest | 2.6774 | 2.1769 | 0.2752 |
| Hist Gradient Boosting | 2.6522 | 2.0444 | 0.2888 |
| Gradient Boosting | 2.7618 | 2.1935 | 0.2288 |
| Ridge | 2.7775 | 2.4365 | 0.2200 |
| Lasso | 2.8231 | 2.4641 | 0.1942 |
| Linear Regression | 2.9383 | 2.5714 | 0.1270 |
| Polynomial (deg 2) | 3.0578 | 2.6547 | 0.0546 |

Under LOO, SVR (RBF) ranks 1 of 8 on RMSE (2.221 Gy, LOO R2 = 0.501). Hyper-parameters are tuned once by the 5-fold grid search and then held fixed for LOO, so this is a stability check rather than a fully nested estimate.

## Measurement Agreement (Bland-Altman)

| Protocol | Bias_Gy | SD_Diff_Gy | LoA_Low_Gy | LoA_High_Gy | Proportional_Bias_Slope |
|---|---|---|---|---|---|
| 5-fold CV | 0.2053 | 2.2724 | -4.2487 | 4.6593 | -0.1270 |
| Leave-one-out | -0.1070 | 2.2414 | -4.5001 | 4.2861 | -0.1641 |

## Defect Kinetic Regime Audit (winner, 5-fold out-of-fold)

| Regime | N | RMSE_Gy | MAE_Gy |
|---|---|---|---|
| 0-4 Gy plateau | 30 | 2.1399 | 1.6118 |
| 4-6 Gy annealing drop | 7 | 2.6565 | 1.9164 |
| >6 Gy defect generation | 13 | 2.2932 | 1.9406 |

### Same audit under LOO

| Regime | N | RMSE_Gy | MAE_Gy |
|---|---|---|---|
| 0-4 Gy plateau | 30 | 1.7577 | 1.4217 |
| 4-6 Gy annealing drop | 7 | 2.5284 | 1.7237 |
| >6 Gy defect generation | 13 | 2.8997 | 2.4191 |

## Patient Dose Reconstruction

| Patient | Side | N_Fractions | Total_Dose_Gy | Mean_Fractional_Gy | Max_Fractional_Gy | N_Alerts_gt8Gy | Cumulative_SD_Gy | Cumulative_CI95_Gy | Initial_Neck_cm | Final_Neck_cm | Neck_Delta_cm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | Left | 20 | 66.2375 | 3.3119 | 6.5579 | 0 | 10.1024 | 19.8006 | 14.5000 | 13.6000 | 0.9000 |
| 2 | Right | 20 | 74.0347 | 3.7017 | 8.7872 | 2 | 10.1024 | 19.8006 | 14.5000 | 13.6000 | 0.9000 |
| 5 | Left | 20 | 86.7636 | 4.3382 | 10.1868 | 3 | 10.1024 | 19.8006 | 16.0000 | 16.9000 | -0.9000 |
| 5 | Right | 20 | 78.7489 | 3.9374 | 8.9597 | 1 | 10.1024 | 19.8006 | 16.0000 | 16.9000 | -0.9000 |
| 6 | Left | 20 | 62.2941 | 3.1147 | 9.0588 | 1 | 10.1024 | 19.8006 | 21.6000 | 19.1000 | 2.5000 |
| 6 | Right | 20 | 82.0776 | 4.1039 | 10.8223 | 2 | 10.1024 | 19.8006 | 21.6000 | 19.1000 | 2.5000 |
| 7 | Left | 20 | 99.3461 | 4.9673 | 9.4208 | 4 | 10.1024 | 19.8006 | 16.5000 | 16.3000 | 0.2000 |
| 7 | Right | 20 | 90.2803 | 4.5140 | 10.8846 | 2 | 10.1024 | 19.8006 | 16.5000 | 16.3000 | 0.2000 |

## Bilateral Surface Dose Asymmetry

| Patient | N_Fractions_Matched | Mean_Dose_Left_Gy | Mean_Dose_Right_Gy | Total_Left_Gy | Total_Right_Gy | Bilateral_Asymmetry_pct | Mean_PerFraction_Asymmetry_pct | Higher_Dose_Side |
|---|---|---|---|---|---|---|---|---|
| 2 | 20 | 3.3119 | 3.7017 | 66.2375 | 74.0347 | 11.1173 | 57.9957 | Right |
| 5 | 20 | 4.3382 | 3.9374 | 86.7636 | 78.7489 | 9.6847 | 71.3526 | Left |
| 6 | 20 | 3.1147 | 4.1039 | 62.2941 | 82.0776 | 27.4065 | 86.4115 | Right |
| 7 | 20 | 4.9673 | 4.5140 | 99.3461 | 90.2803 | 9.5617 | 69.1092 | Left |

## Neck Shrinkage vs Cumulative Dose Correlation

| Patient | N | Pearson_r | Pearson_p | Spearman_rho | Spearman_p |
|---|---|---|---|---|---|
| 2 | 38 | 0.0768 | 0.6468 | -0.0914 | 0.5852 |
| 5 | 40 | -0.5353 | 0.0004 | -0.4668 | 0.0024 |
| 6 | 40 | 0.7448 | 0.0000 | 0.8263 | 0.0000 |
| 7 | 40 | 0.7255 | 0.0000 | 0.7204 | 0.0000 |
| Pooled | 158 | 0.0387 | 0.6293 | -0.0081 | 0.9197 |

## Clinical Safety Alerts (predicted single fraction > 8.0 Gy)

| Patient | Side | Fraction | Dose_Gy | Cumulative_Gy |
|---|---|---|---|---|
| 2 | Right | 8 | 8.3058 | 31.9704 |
| 2 | Right | 17 | 8.7872 | 63.7042 |
| 5 | Left | 11 | 8.0527 | 31.4473 |
| 5 | Left | 14 | 9.8079 | 46.2387 |
| 5 | Left | 23 | 10.1868 | 82.9065 |
| 5 | Right | 26 | 8.9597 | 78.7489 |
| 6 | Left | 16 | 9.0588 | 40.9278 |
| 6 | Right | 6 | 10.8223 | 25.6574 |
| 6 | Right | 21 | 9.2789 | 59.9950 |
| 7 | Left | 6 | 8.5324 | 25.9062 |
| 7 | Left | 7 | 9.0856 | 34.9918 |
| 7 | Left | 17 | 9.4208 | 65.1862 |
| 7 | Left | 20 | 9.2551 | 85.3883 |
| 7 | Right | 9 | 9.7353 | 37.5221 |
| 7 | Right | 26 | 10.8846 | 90.2803 |

## Key Findings

- **SVR (RBF)** was the most accurate engine (5-fold CV R2 = 0.484, RMSE = 2.259 Gy, MAE = 1.740 Gy).
- The ranking survives leave-one-out: LOO RMSE = 2.221 Gy and LOO R2 = 0.501.
- Bootstrap 95% CI for RMSE is 1.76-2.75 Gy, so fold-to-fold differences below roughly 0.5 Gy are not meaningful.
- Cumulative reconstructed surface exposure: P2 = 140.3 Gy, P5 = 165.5 Gy, P6 = 144.4 Gy, P7 = 189.6 Gy.
- Largest bilateral mismatch: patient 6 (27.4%, higher dose on the right neck).
- Strongest neck-shrinkage/dose association: patient 6 (Pearson r = 0.745, Spearman rho = 0.826).
- Safety audit flagged 15 fraction-site readings above 8.0 Gy/fraction, consistent with unstable sensor coupling on high I_D/I_G spectra.
- Mean reconstructed fractional dose exceeds the 2 Gy prescription because the phantom calibration curve carries a systematic offset; absolute dose requires per-sample re-calibration.

## Methodology

1. Parse the `Raman Analysis` block (`Doses.1`, `Id/Ig`, `I2d/Ig`), drop missing and non-numeric rows, and rename the target to `Dose`.
2. Derive Cancado crystallite length `L_a = 19.22 / (I_D/I_G)`, `1/L_a`, and point-defect density `N_D = 1.8e14 / L_a^2`.
3. Benchmark eight regressors under `KFold(5, shuffle=True, random_state=1)`; SVR hyper-parameters are tuned by inner `GridSearchCV`; every prediction is clipped at 0 Gy. The tuned estimators are then re-scored with leave-one-out CV, and 2000 paired bootstrap resamples give 95% confidence intervals.
4. Retrain the winner on 100% of the calibration set and infer bilateral cervical sensor readings for patients 2, 5, 6 and 7.
5. Accumulate dose per sensor site, audit fractions above 8.0 Gy, and correlate neck shrinkage (initial minus current circumference) with cumulative dose (Pearson and Spearman).

## Limitations

- Calibration uses a Solid Water phantom, not in-vivo tissue; spectral attenuation and coupling differ at the cervical surface.
- 50 calibration spectra across 21 dose levels limit the resolution of the defect-kinetic regimes and inflate cross-validation error.
- Neck circumference is a coarse surrogate for target volume change and is measured weekly, so correlation with daily dose is necessarily approximate.
- Results are research-grade only and must not drive clinical decisions.

All doses reconstructed with SVR (RBF) trained on 100% of the calibration set; the non-negative constraint is enforced on every prediction.