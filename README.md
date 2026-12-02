# AI-Assisted Non-Destructive In Vivo Skin Dosimetry (NPC Radiotherapy)

Graphene Raman spectroscopy -> physics-informed regression -> per-fraction surface dose for
nasopharyngeal carcinoma (NPC) patients on a 6 MV LINAC.

## Dashboard (Streamlit)

```bash
streamlit run app.py
```

Four modules, Krillion-inspired dark terminal theme, no decorative overlays on charts:

1. **Calibration** - engine selector, calibration curve, 5-fold / LOO leaderboard, parity,
   Bland-Altman, residual-by-dose and regime tabs.
2. **Patients** - bilateral daily and cumulative dose with per-fraction uncertainty.
3. **Safety & shrinkage** - neck contraction vs cumulative dose, >8 Gy alerts.
4. **Upload & infer** - train on your own calibration CSV/XLSX or score new sensor readings;
   validated data stays the default and is restored with one click.

Uploads accept column aliases: `Id/Ig` / `ID_IG` / `I_D/I_G`, `I2d/Ig` / `I2D_IG`,
`Dose` / `Doses.1` / `Dose (Gy)`, plus optional `Patient`, `Side`, `Fraction`, `Neck (cm)`.
Demo files live in `demo_uploads/`.

## Pipeline

| Phase | Module | What happens |
|---|---|---|
| 1 | `src/dosimetry.py` | Parse workbooks, clean, derive `L_a`, `1/L_a`, `N_D` |
| 2 | `src/dosimetry.py` | 5-fold CV (selection) + leave-one-out (robustness), bootstrap CIs, defect-regime audit |
| 3 | `src/dosimetry.py` | Full-set retrain, patient inference, alerts, cumulative dose, correlations |
| 4 | `app.py` | Dashboard, uploads, diagnostics |
| 5 | `outputs/` | Metrics, per-patient doses, `summary.md`, `summary.json`, `report.html` |

Calibration block: `Doses.1`, `Id/Ig`, `I2d/Ig` (50 spectra, 0-10 Gy, 0.5 Gy steps).
Physics features: `L_a = 19.22/(I_D/I_G)`, `N_D = 1.8e14/L_a^2`.

## Run the analysis

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt

python run_pipeline.py      # outputs/*.csv, summary.md, summary.json
python export_report.py     # outputs/report.html
```

## Current results

- Winner (5-fold): **SVR (RBF)**, RMSE 2.259 Gy, MAE 1.740 Gy, R² 0.484,
  bootstrap 95% RMSE CI 1.76-2.75 Gy.
- Leave-one-out: RMSE 2.221 Gy, MAE 1.723 Gy, R² 0.501 - the ranking holds.
- Bland-Altman: bias +0.21 Gy (5-fold), 95% limits -4.25 to +4.66 Gy.
- 15 fraction-site readings flagged above 8.0 Gy/fraction.
- Neck shrinkage vs cumulative dose: P6 r = 0.745, P7 r = 0.726, P2 r = 0.077, P5 r = -0.535.

LOO hyper-parameters are tuned once by the 5-fold grid search and held fixed, so it is a
stability check rather than a fully nested estimate.

Research prototype only - not a medical device.
