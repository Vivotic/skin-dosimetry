from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.dosimetry import (
    ALERT_THRESHOLD_GY,
    add_physics_features,
    bland_altman,
    build_models,
    calibration_feature_grid,
    correlate_shrinkage,
    evaluate_models,
    bilateral_summary,
    predict_patients,
    regime_audit,
)
from src.uploads import prepare_calibration, prepare_predictions, read_upload

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

CYAN = "#4de3ff"
PINK = "#ff5d8f"
AMBER = "#ffd166"
INK = "#e8f1ff"
MUTED = "#9db4d2"
PANEL = "#060d1a"
GRID = "#1b2c47"
POINT = "#a9c3e2"

MODEL_ORDER = [
    "Polynomial (deg 2)",
    "SVR (RBF)",
    "Ridge",
    "Random Forest",
    "Gradient Boosting",
]

st.set_page_config(
    page_title="Skin Dosimetry · the daily dose",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=VT323&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: #050a14 !important; color: #e8f1ff;
  font-family: 'VT323', ui-monospace, monospace !important;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 8px; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainMenu"] { display: none; }
.block-container { padding: 1.1rem 1.6rem 3rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #0a1626; border-right: 1px solid #1b3050; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] span, [data-testid="stSidebar"] div { color: #c7d7e8; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e8f1ff; letter-spacing: .12em; }

h1, h2, h3, h4 { font-family: 'VT323', monospace !important; letter-spacing: .06em; }
p, label, li, td, th, input, textarea, button { font-family: 'VT323', monospace !important; }

.hero {
  background: #101d33; border: 1px solid #1b3050;
  box-shadow: 0 0 0 2px #050a14, 0 0 0 4px #1b3050, 8px 8px 0 #02050bd9;
  padding: 18px 22px 14px; margin-bottom: 16px;
}
.hero h1 { margin: 0; font-size: 2.45rem; line-height: 1; color: #f2f8ff;
  text-shadow: -2px 1px #ff5d8f, 2px -1px #4de3ff; letter-spacing: .04em; }
.hero .tag { color: #4de3ff; letter-spacing: .34em; font-size: 1rem; margin: 6px 0 2px; }
.hero .sub { color: #9db4d2; font-size: .95rem; letter-spacing: .06em; }
.chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.chip { font-size: .8rem; letter-spacing: .14em; text-transform: uppercase; color: #9db4d2;
  border: 1px solid #1b3050; background: #0a1626; padding: 3px 9px 1px; }
.chip b { color: #e8f1ff; font-weight: 400; }
.chip.cy { color: #4de3ff; border-color: #4de3ff55; }
.chip.pk { color: #ff5d8f; border-color: #ff5d8f55; }
.chip.am { color: #ffd166; border-color: #ffd16655; }

.section-title { font-size: 1.15rem; letter-spacing: .16em; text-transform: uppercase;
  color: #e8f1ff; margin: 2px 0 2px; }
.section-sub { font-size: .9rem; color: #8fa6c2; margin-bottom: 10px; }

.metric-card { background: #060d1a; border: 1px solid #1b3050; padding: 10px 13px 8px;
  box-shadow: inset 0 2px #e8f1ff0f; }
.metric-label { font-size: .78rem; letter-spacing: .18em; text-transform: uppercase; color: #8fa6c2; }
.metric-value { font-size: 2rem; line-height: 1; margin-top: 2px; color: #e8f1ff; }
.metric-value.cy { color: #4de3ff; }
.metric-value.am { color: #ffd166; }
.metric-sub { font-size: .74rem; letter-spacing: .08em; color: #6f87a6; text-transform: uppercase; margin-top: 2px; }

.alert { border: 1px solid; padding: 10px 13px; font-size: .92rem; margin-bottom: 8px; }
.alert.danger { background: #14080f; border-color: #ff5d8f66; color: #ffd7e2; }
.alert.ok { background: #061a17; border-color: #4de3ff55; color: #c8f7f2; }
.alert strong { color: #ff5d8f; font-weight: 400; letter-spacing: .1em; }
.alert.ok strong { color: #4de3ff; }

.stButton > button, .stDownloadButton > button {
  background: #101d33; color: #e8f1ff; border: 0; border-radius: 0;
  box-shadow: 0 0 0 2px #050a14, 0 0 0 4px #1b3050, 0 4px 0 4px #0d1a2e;
  padding: .5rem 1.1rem .35rem; letter-spacing: .14em; text-transform: uppercase;
  font-size: 1rem; min-height: 2.45rem; line-height: 1.05;
}
.stButton > button[kind="primary"] {
  background: #4de3ff; color: #04121c;
  box-shadow: 0 0 0 2px #050a14, 0 0 0 4px #4de3ff, 0 4px 0 4px #123048;
}
.stButton > button[kind="primary"]:hover { background: #7deaff; color: #04121c; }
.stButton > button[kind="primary"] p { color: #04121c; }
.stButton > button:hover, .stDownloadButton > button:hover {
  color: #4de3ff; box-shadow: 0 0 0 2px #050a14, 0 0 0 4px #4de3ff, 0 4px 0 4px #123048, 0 0 18px #4de3ff44;
}
.stButton > button:focus:not(:active) { border: 0; color: #4de3ff; }

[data-baseweb="select"] > div {
  background: #0a1626; border: 1px solid #1b3050; border-radius: 0; color: #e8f1ff;
}
[data-baseweb="popover"] div { background: #0a1626; color: #e8f1ff; }
[data-testid="stFileUploaderDropzone"] {
  background: #060d1a; border: 1px dashed #2b4a6b; border-radius: 0;
}
[data-testid="stFileUploaderDropzone"] button { border-radius: 0; }
[data-testid="stDataFrame"] { border: 1px solid #1b3050; }
[data-testid="stDataFrame"] * { font-family: 'VT323', monospace !important; font-size: .95rem; }

.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #1b3050; }
.stTabs [data-baseweb="tab"] {
  background: #0a1626; border: 1px solid #1b3050; border-radius: 0;
  color: #8fa6c2; text-transform: uppercase; letter-spacing: .12em; padding: 4px 13px;
}
.stTabs [aria-selected="true"] { background: #122a44; color: #e8f1ff; box-shadow: inset 0 -3px #4de3ff; }
.stTabs [data-baseweb="tab-highlight"] { background: transparent; }

[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: 3px 6px; border: 1px solid transparent; letter-spacing: .08em;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { border-color: #1b3050; }

.footer { color: #4c5f7e; font-size: .78rem; letter-spacing: .1em; text-transform: uppercase;
  text-align: center; padding-top: 16px; line-height: 1.8; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_bundle() -> dict:
    required = ["model_metrics.csv", "calibration_scatter.csv", "patients_raw.csv", "summary.json"]
    if not all((OUT / f).exists() for f in required):
        from src.dosimetry import run

        run(verbose=False)
    bundle = {p.stem: pd.read_csv(p) for p in OUT.glob("*.csv")}
    bundle["summary"] = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    return bundle


@st.cache_resource(show_spinner=False)
def fit_engine(cal: pd.DataFrame, name: str, params_json: str):
    spec = build_models()[name]
    est = spec["estimator"]
    params = json.loads(params_json) if params_json else {}
    if params:
        est.set_params(**params)
    est.fit(cal[spec["features"]], cal["Dose"].to_numpy(float))
    return est


def metric_card(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value {tone}">{value}</div>'
        f'<div class="metric-sub">{sub}</div></div>'
    )


def style_fig(fig: go.Figure, height: int = 430, title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family="VT323, ui-monospace, monospace", size=15, color="#c7d7e8"),
        margin=dict(l=8, r=8, t=46, b=56),
        title=dict(text=title, font=dict(size=19, color=INK), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, font=dict(size=14)),
        hoverlabel=dict(bgcolor="#101d33", bordercolor=CYAN, font=dict(family="VT323", size=14, color=INK)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#24395c", tickfont=dict(size=13))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#24395c", tickfont=dict(size=13))
    return fig


def banner(kind: str, text: str) -> None:
    st.markdown(f'<div class="alert {kind}">{text}</div>', unsafe_allow_html=True)


def current_bundle(data: dict) -> dict:
    custom = st.session_state.get("custom")
    if custom:
        return custom
    metrics = data["model_metrics"]
    return {
        "label": "validated",
        "cal": data["calibration_scatter"],
        "metrics": metrics,
        "oof": data["oof_predictions"],
        "loo": data["loo_predictions"],
        "curves": data["calibration_curves"],
        "diagnostics": data["diagnostics"],
        "winner": data["summary"]["winner"],
        "fitted": {},
        "rmse": float(data["summary"]["winner_metrics"]["RMSE_Gy"]),
    }


def engine_for(bundle: dict, name: str):
    if name in bundle.get("fitted", {}):
        return bundle["fitted"][name]
    row = bundle["metrics"][bundle["metrics"]["Model"] == name].iloc[0]
    return fit_engine(bundle["cal"], name, row.get("Best_Params") or "")


def build_curves(cal: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    id_grid = np.linspace(cal["ID_IG"].min(), cal["ID_IG"].max(), 200)
    grid = calibration_feature_grid(id_grid, float(cal["I2D_IG"].median()))
    rows = []
    for name, est in fitted.items():
        feats = build_models()[name]["features"]
        pred = np.clip(est.predict(grid[feats]), 0, None)
        rows += [
            {"Model": name, "ID_IG": float(x), "Predicted_Dose_Gy": float(p)}
            for x, p in zip(grid["ID_IG"], pred)
        ]
    return pd.DataFrame(rows)


def train_uploaded(cal: pd.DataFrame) -> dict:
    metrics, oof, loo, fitted = evaluate_models(cal)
    winner = metrics.iloc[0]["Model"]
    curves = build_curves(cal, fitted)
    diagnostics = pd.DataFrame(
        [
            {"Protocol": "5-fold CV", **bland_altman(cal["Dose"], oof[winner].to_numpy(float))},
            {"Protocol": "Leave-one-out", **bland_altman(cal["Dose"], loo[winner].to_numpy(float))},
        ]
    )
    return {
        "label": "custom",
        "cal": cal,
        "metrics": metrics,
        "oof": oof,
        "loo": loo,
        "curves": curves,
        "diagnostics": diagnostics,
        "winner": winner,
        "fitted": fitted,
        "rmse": float(metrics.iloc[0]["RMSE_Gy"]),
    }


data = load_bundle()
if "custom" not in st.session_state:
    st.session_state.custom = None
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "active_model" not in st.session_state:
    st.session_state.active_model = data["summary"]["winner"]

bundle = current_bundle(data)
metrics = bundle["metrics"]
default_winner = data["summary"]["winner"]
active_engine = st.session_state.active_model
if active_engine not in set(metrics["Model"]):
    active_engine = bundle["winner"]
    st.session_state.active_model = active_engine

row = metrics[metrics["Model"] == active_engine].iloc[0]
model_options = [m for m in MODEL_ORDER if m in set(metrics["Model"])]
model_options += [m for m in metrics["Model"] if m not in model_options]

st.markdown(
    f"""
    <div class="hero">
      <h1>SKIN DOSIMETRY</h1>
      <div class="tag">THE DAILY DOSE</div>
      <div class="sub">Graphene Raman · NPC radiotherapy · LINAC 6 MV · physics-informed regression</div>
      <div class="chips">
        <span class="chip cy">dataset <b>{bundle['label']}</b></span>
        <span class="chip">calibration <b>N = {len(bundle['cal'])}</b></span>
        <span class="chip am">engine <b>{active_engine}</b></span>
        <span class="chip">5-fold R² <b>{row['R2']:.3f}</b></span>
        <span class="chip">LOO R² <b>{row['LOO_R2']:.3f}</b></span>
        <span class="chip pk">alerts <b>{data['summary']['n_alerts']}</b></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### NAVIGATION")
    module = st.radio(
        "Module",
        [
            "01 · Calibration",
            "02 · Patients",
            "03 · Safety & shrinkage",
            "04 · Upload & infer",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### DATASET")
    st.caption(
        "Validated phantom calibration is active."
        if not st.session_state.custom
        else "Custom upload is active. Numbers are provisional."
    )
    if st.session_state.custom and st.button("Restore validated data"):
        st.session_state.custom = None
        st.session_state.prediction = None
        st.session_state.active_model = default_winner
        st.rerun()
    st.markdown("---")
    st.caption("SIX1022 · Group 8 · research prototype")
    st.caption("Not a medical device.")

if module.startswith("01"):
    st.markdown('<div class="section-title">Calibration model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Switch engines and inspect cross-validated response. '
        "Curves are 1-D slices with I2D/IG fixed at the median.</div>",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([1, 2])
    with col_a:
        model_name = st.selectbox(
            "Inference engine",
            model_options,
            index=model_options.index(active_engine) if active_engine in model_options else 0,
        )
    with col_b:
        st.caption(
            "5-fold CV selects the engine; leave-one-out is reported as a robustness check. "
            "Bootstrap intervals use 2000 paired resamples of out-of-fold predictions."
        )

    st.session_state.active_model = model_name
    mrow = metrics[metrics["Model"] == model_name].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("RMSE", f"{mrow['RMSE_Gy']:.3f}", "Gy · 5-fold", "cy"), unsafe_allow_html=True)
    c2.markdown(
        metric_card(
            "MAE", f"{mrow['MAE_Gy']:.3f}", f"95% CI {mrow['CI_MAE_Low']:.2f}–{mrow['CI_MAE_High']:.2f}"
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        metric_card(
            "R²",
            f"{mrow['R2']:.3f}",
            f"95% CI {mrow['CI_R2_Low']:.2f}–{mrow['CI_R2_High']:.2f}",
            "am",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        metric_card(
            "LOO RMSE",
            f"{mrow['LOO_RMSE_Gy']:.3f}",
            f"LOO R² {mrow['LOO_R2']:.3f}",
        ),
        unsafe_allow_html=True,
    )

    scatter = bundle["cal"]
    curve = bundle["curves"][bundle["curves"]["Model"] == model_name]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scatter["ID_IG"],
            y=scatter["Dose"],
            mode="markers",
            name="LINAC points",
            marker=dict(size=9, color=POINT, line=dict(width=1, color="#050a14")),
            hovertemplate="I_D/I_G %{x:.3f}<br>Dose %{y:.2f} Gy<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=curve["ID_IG"],
            y=curve["Predicted_Dose_Gy"],
            mode="lines",
            name=f"{model_name} response",
            line=dict(color=CYAN, width=3),
            hovertemplate="I_D/I_G %{x:.3f}<br>Predicted %{y:.2f} Gy<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="I_D / I_G ratio", yaxis_title="Surface dose (Gy)")
    st.plotly_chart(style_fig(fig, 470, f"{model_name} · calibration response"), width="stretch")

    tabs = st.tabs(["Leaderboard", "Parity", "Bland–Altman", "Residuals", "Regimes"])

    with tabs[0]:
        board = metrics[
            ["Model", "RMSE_Gy", "MAE_Gy", "R2", "RMSE_Fold_Std", "LOO_RMSE_Gy", "LOO_R2"]
        ].rename(
            columns={
                "RMSE_Gy": "RMSE",
                "MAE_Gy": "MAE",
                "R2": "R²",
                "RMSE_Fold_Std": "fold SD",
                "LOO_RMSE_Gy": "LOO RMSE",
                "LOO_R2": "LOO R²",
            }
        )
        st.dataframe(
            board.style.format(
                {
                    "RMSE": "{:.3f}",
                    "MAE": "{:.3f}",
                    "R²": "{:.3f}",
                    "fold SD": "{:.3f}",
                    "LOO RMSE": "{:.3f}",
                    "LOO R²": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{model_name} hyper-parameters tuned by inner GridSearchCV: "
            + str(mrow.get("Best_Params", "{}"))
        )

    with tabs[1]:
        oof = bundle["oof"]
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=oof["Dose"],
                y=oof[model_name],
                mode="markers",
                name=model_name,
                marker=dict(size=8, color=POINT, line=dict(width=1, color="#050a14")),
                hovertemplate="Measured %{x:.2f} Gy<br>Predicted %{y:.2f} Gy<extra></extra>",
            )
        )
        fig2.add_trace(
            go.Scatter(
                x=[0, 10],
                y=[0, 10],
                mode="lines",
                name="identity",
                line=dict(color="#5d739c", dash="dash", width=1.5),
            )
        )
        fig2.update_layout(xaxis_title="Measured dose (Gy)", yaxis_title="Predicted dose (Gy)")
        st.plotly_chart(style_fig(fig2, 400, "Out-of-fold parity"), width="stretch")

    with tabs[2]:
        oof = bundle["oof"]
        ba = bland_altman(bundle["cal"]["Dose"], oof[model_name].to_numpy(float))
        mean = (bundle["cal"]["Dose"] + oof[model_name]) / 2
        diff = oof[model_name] - bundle["cal"]["Dose"]
        fig3 = go.Figure()
        fig3.add_trace(
            go.Scatter(
                x=mean,
                y=diff,
                mode="markers",
                name="fractions",
                marker=dict(size=8, color=POINT, line=dict(width=1, color="#050a14")),
                hovertemplate="Mean %{x:.2f} Gy<br>Δ %{y:.2f} Gy<extra></extra>",
            )
        )
        for y, label, color in (
            (ba["Bias_Gy"], "bias", AMBER),
            (ba["LoA_Low_Gy"], "LoA low", PINK),
            (ba["LoA_High_Gy"], "LoA high", PINK),
        ):
            fig3.add_hline(
                y=y,
                line=dict(color=color, dash="dash", width=1.4),
                annotation_text=f"{label} {y:+.2f}",
                annotation_position="top left",
                annotation_font_color=color,
            )
        fig3.update_layout(xaxis_title="Mean of measured and predicted (Gy)", yaxis_title="Predicted − measured (Gy)")
        st.plotly_chart(style_fig(fig3, 400, "Bland–Altman agreement"), width="stretch")
        st.caption(
            f"Bias {ba['Bias_Gy']:+.2f} Gy · SD {ba['SD_Diff_Gy']:.2f} Gy · "
            f"95% limits {ba['LoA_Low_Gy']:+.2f} to {ba['LoA_High_Gy']:+.2f} Gy · "
            f"proportional-bias slope {ba['Proportional_Bias_Slope']:+.3f}"
        )

    with tabs[3]:
        oof = bundle["oof"]
        resid = oof[model_name] - bundle["cal"]["Dose"]
        fig4 = go.Figure()
        fig4.add_trace(
            go.Scatter(
                x=bundle["cal"]["Dose"],
                y=resid,
                mode="markers",
                name="residual",
                marker=dict(size=8, color=POINT, line=dict(width=1, color="#050a14")),
                hovertemplate="Dose %{x:.2f} Gy<br>Residual %{y:+.2f} Gy<extra></extra>",
            )
        )
        fig4.add_hline(y=0, line=dict(color="#5d739c", width=1))
        for x in (4, 6):
            fig4.add_vline(x=x, line=dict(color="#2b4a6b", dash="dot", width=1))
        fig4.update_layout(xaxis_title="Measured dose (Gy)", yaxis_title="Residual (Gy)")
        st.plotly_chart(style_fig(fig4, 400, "Residuals by dose regime"), width="stretch")
        st.caption(
            "Vertical guides mark the 4 Gy plateau/annealing boundary and the 6 Gy "
            "annealing/generation boundary."
        )

    with tabs[4]:
        reg = regime_audit(bundle["cal"], bundle["oof"][model_name].to_numpy(float))
        reg_loo = regime_audit(bundle["cal"], bundle["loo"][model_name].to_numpy(float))
        reg = reg.merge(reg_loo[["Regime", "RMSE_Gy"]].rename(columns={"RMSE_Gy": "LOO_RMSE"}), on="Regime")
        fig5 = go.Figure()
        fig5.add_trace(go.Bar(x=reg["Regime"], y=reg["RMSE_Gy"], name="5-fold", marker_color=CYAN))
        fig5.add_trace(go.Bar(x=reg["Regime"], y=reg["LOO_RMSE"], name="LOO", marker_color=AMBER))
        fig5.update_layout(barmode="group", yaxis_title="RMSE (Gy)")
        st.plotly_chart(style_fig(fig5, 360, "Error by defect-kinetic regime"), width="stretch")
        st.dataframe(
            reg.rename(
                columns={
                    "RMSE_Gy": "5-fold RMSE",
                    "MAE_Gy": "5-fold MAE",
                    "LOO_RMSE": "LOO RMSE",
                }
            ).style.format({"5-fold RMSE": "{:.3f}", "5-fold MAE": "{:.3f}", "LOO RMSE": "{:.3f}"}),
            hide_index=True,
            width="stretch",
        )

elif module.startswith("02"):
    st.markdown('<div class="section-title">Patient dose progression</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-sub">Bilateral cervical sensors reconstructed with '
        f"<b>{active_engine}</b> (σ = {row['RMSE_Gy']:.2f} Gy per fraction).</div>",
        unsafe_allow_html=True,
    )
    if st.session_state.custom:
        banner("ok", "<strong>CUSTOM ENGINE</strong> Patient curves below use the custom-calibrated winner, not the validated SVR.")

    est = engine_for(bundle, active_engine)
    patients = add_physics_features(data["patients_raw"])
    doses = predict_patients(
        est, patients, build_models()[active_engine]["features"], float(row["RMSE_Gy"])
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        pid = st.selectbox("Patient", sorted(doses["Patient"].unique()), index=1)
    with c2:
        side = st.selectbox("Sensor side", ["Left", "Right"])
    with c3:
        st.caption("Doses clipped at 0 Gy. Cumulative bands assume independent fraction errors.")

    sub = doses[(doses["Patient"] == pid) & (doses["Side"] == side)].sort_values("Fraction")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(metric_card("Fractions", f"{len(sub)}", f"patient {pid} · {side.lower()}"), unsafe_allow_html=True)
    k2.markdown(metric_card("Cumulative", f"{sub['Dose_Gy'].sum():.2f}", "Gy · Σ D_i", "cy"), unsafe_allow_html=True)
    k3.markdown(metric_card("Peak fraction", f"{sub['Dose_Gy'].max():.2f}", "Gy", "am"), unsafe_allow_html=True)
    k4.markdown(metric_card("Safety flags", f"{int(sub['Alert'].sum())}", "> 8.0 Gy"), unsafe_allow_html=True)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=sub["Fraction"],
            y=sub["Dose_Gy"],
            name="Fractional dose",
            marker_color="rgba(77,227,255,.55)",
            hovertemplate="Fraction %{x}<br>%{y:.2f} Gy<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["Fraction"],
            y=sub["Cumulative_Gy"],
            mode="lines+markers",
            name="Cumulative dose",
            line=dict(color=CYAN, width=3),
            marker=dict(size=6, color=CYAN),
            hovertemplate="Fraction %{x}<br>Cumulative %{y:.2f} Gy<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(y=ALERT_THRESHOLD_GY, line=dict(color=PINK, dash="dot", width=1.4))
    fig.update_yaxes(title_text="Fractional dose (Gy)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="Cumulative dose (Gy)", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_xaxes(title_text="Treatment fraction")
    st.plotly_chart(style_fig(fig, 440, f"Patient {pid} · {side} cervical sensor"), width="stretch")

    st.markdown('<div class="section-title">Bilateral overlay</div>', unsafe_allow_html=True)
    psub = doses[doses["Patient"] == pid]
    fig2 = go.Figure()
    for s, color in (("Left", CYAN), ("Right", "#5d8cff")):
        g = psub[psub["Side"] == s].sort_values("Fraction")
        fig2.add_trace(
            go.Scatter(
                x=g["Fraction"],
                y=g["Dose_Gy"],
                mode="lines+markers",
                name=f"{s} dose",
                line=dict(color=color, width=2.2),
                marker=dict(size=6),
            )
        )
    fig2.add_hline(y=ALERT_THRESHOLD_GY, line=dict(color=PINK, dash="dot", width=1.3))
    fig2.update_layout(xaxis_title="Treatment fraction", yaxis_title="Fractional dose (Gy)")
    st.plotly_chart(style_fig(fig2, 370, "Left vs right surface dose"), width="stretch")

    table = sub[
        ["Fraction", "ID_IG", "I2D_IG", "La_nm", "Dose_Gy", "Cumulative_Gy", "Neck_cm", "Alert"]
    ].copy()
    table["Alert"] = np.where(table["Alert"].astype(bool), "⚠ SPIKE", "OK")
    st.dataframe(
        table.rename(
            columns={
                "ID_IG": "I_D/I_G",
                "I2D_IG": "I_2D/I_G",
                "La_nm": "L_a (nm)",
                "Dose_Gy": "Dose (Gy)",
                "Cumulative_Gy": "Cumulative (Gy)",
                "Neck_cm": "Neck (cm)",
            }
        ).style.format(
            {
                "I_D/I_G": "{:.3f}",
                "I_2D/I_G": "{:.3f}",
                "L_a (nm)": "{:.2f}",
                "Dose (Gy)": "{:.3f}",
                "Cumulative (Gy)": "{:.3f}",
                "Neck (cm)": "{:.1f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

elif module.startswith("03"):
    st.markdown('<div class="section-title">Shrinkage & clinical safety</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Neck contour contraction against cumulative dose, with '
        "fraction-level spike alerts.</div>",
        unsafe_allow_html=True,
    )

    est = engine_for(bundle, active_engine)
    patients = add_physics_features(data["patients_raw"])
    doses = predict_patients(
        est, patients, build_models()[active_engine]["features"], float(row["RMSE_Gy"])
    )
    corr = correlate_shrinkage(doses)
    bilat = bilateral_summary(doses)

    c1, c2 = st.columns([1, 3])
    with c1:
        pid = st.selectbox("Patient", sorted(doses["Patient"].unique()), index=1)
    sub = doses[doses["Patient"] == pid].sort_values(["Side", "Fraction"])
    alerts = sub[sub["Alert"]]

    if len(alerts):
        names = ", ".join(
            f"{r.Side[0]}-F{int(r.Fraction)} ({r.Dose_Gy:.1f} Gy)" for r in alerts.itertuples()
        )
        banner(
            "danger",
            f"<strong>⚠ SAFETY ALERT · PATIENT {pid}</strong><br>{len(alerts)} fraction(s) above "
            f"8.0 Gy — {names}. Verify sensor coupling and re-acquire the spectrum.",
        )
    else:
        banner("ok", f"<strong>✓ NO SPIKE</strong> All reconstructed fractions for patient {pid} are ≤ 8.0 Gy.")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    contour = sub.dropna(subset=["Neck_cm"]).drop_duplicates("Fraction").sort_values("Fraction")
    fig.add_trace(
        go.Scatter(
            x=contour["Fraction"],
            y=contour["Delta_cm"],
            mode="lines+markers",
            name="Neck shrinkage Δ (cm)",
            line=dict(color=CYAN, width=2.6),
            marker=dict(size=7),
        ),
        secondary_y=False,
    )
    cum = sub.groupby("Fraction")["Cumulative_Gy"].mean()
    fig.add_trace(
        go.Scatter(
            x=cum.index,
            y=cum.values,
            mode="lines",
            name="Cumulative dose (Gy)",
            line=dict(color=AMBER, width=3),
            fill="tozeroy",
            fillcolor="rgba(255,209,102,.07)",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Neck shrinkage Δ (cm)", secondary_y=False)
    fig.update_yaxes(
        title_text="Cumulative dose (Gy)",
        secondary_y=True,
        showgrid=False,
        range=[0, float(cum.max()) * 1.06],
    )
    fig.update_xaxes(title_text="Treatment fraction")
    st.plotly_chart(style_fig(fig, 450, f"Patient {pid} · contour contraction vs dose"), width="stretch")

    rc = corr[corr["Patient"].astype(str) == str(pid)]
    bc = bilat[bilat["Patient"] == pid]
    m1, m2, m3, m4 = st.columns(4)
    if len(rc):
        r = rc.iloc[0]
        m1.markdown(metric_card("Pearson r", f"{r['Pearson_r']:.3f}", f"p = {r['Pearson_p']:.4f} · N = {int(r['N'])}", "cy"), unsafe_allow_html=True)
        m2.markdown(metric_card("Spearman ρ", f"{r['Spearman_rho']:.3f}", f"p = {r['Spearman_p']:.4f}"), unsafe_allow_html=True)
    if len(bc):
        b = bc.iloc[0]
        m3.markdown(metric_card("Asymmetry", f"{b['Bilateral_Asymmetry_pct']:.1f}%", f"higher {b['Higher_Dose_Side'].lower()} neck", "am"), unsafe_allow_html=True)
        m4.markdown(metric_card("Total L / R", f"{b['Total_Left_Gy']:.0f} / {b['Total_Right_Gy']:.0f}", "Gy per site"), unsafe_allow_html=True)

    cA, cB = st.columns(2)
    with cA:
        fig2 = go.Figure(
            go.Bar(
                x=bilat["Patient"].astype(str),
                y=bilat["Bilateral_Asymmetry_pct"],
                marker_color=[CYAN if v < bilat["Bilateral_Asymmetry_pct"].median() else AMBER for v in bilat["Bilateral_Asymmetry_pct"]],
                text=[f"{v:.1f}%" for v in bilat["Bilateral_Asymmetry_pct"]],
                textposition="outside",
            )
        )
        fig2.update_xaxes(type="category")
        fig2.update_layout(xaxis_title="Patient", yaxis_title="Total dose asymmetry (%)")
        st.plotly_chart(style_fig(fig2, 330, "Bilateral asymmetry"), width="stretch")
    with cB:
        fig3 = go.Figure(
            go.Bar(
                x=corr["Patient"].astype(str),
                y=corr["Pearson_r"],
                marker_color=[PINK if v < 0 else CYAN for v in corr["Pearson_r"]],
                text=[f"{v:.2f}" for v in corr["Pearson_r"]],
                textposition="outside",
                customdata=corr["Spearman_rho"],
                hovertemplate="Patient %{x}<br>r %{y:.3f}<br>ρ %{customdata:.3f}<extra></extra>",
            )
        )
        fig3.add_hline(y=0, line=dict(color="#5d739c", width=1))
        fig3.update_xaxes(type="category")
        fig3.update_layout(xaxis_title="Patient", yaxis_title="Pearson r")
        st.plotly_chart(style_fig(fig3, 330, "Shrinkage correlation"), width="stretch")

if module.startswith("04"):
    st.markdown('<div class="section-title">Upload & infer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Bring your own calibration spectra or score new sensor readings. '
        "Uploads live only in this session and never overwrite the validated dataset.</div>",
        unsafe_allow_html=True,
    )

    tab_cal, tab_pred = st.tabs(["Calibrate / train", "Predict"])

    with tab_cal:
        st.caption(
            "Required columns (aliases accepted): Dose, Id/Ig, I2d/Ig. "
            "The file is cleaned, physics features are derived, and every engine is re-benchmarked."
        )
        up = st.file_uploader("Calibration CSV or XLSX", type=["csv", "xlsx", "xls"], key="cal_upload")
        if up is not None:
            try:
                raw = read_upload(up)
                st.dataframe(raw.head(8), hide_index=True, width="stretch")
                st.caption(f"{len(raw)} rows · {len(raw.columns)} columns detected in {up.name}")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

            if st.button("Train & benchmark", type="primary"):
                try:
                    cal, notes = prepare_calibration(raw)
                    with st.spinner("Tuning engines · 5-fold + leave-one-out · about 30 s"):
                        result = train_uploaded(cal)
                    st.session_state.custom = result
                    st.session_state.prediction = None
                    st.session_state.active_model = result["winner"]
                    st.success(
                        f"Trained on {notes['rows_used']} spectra "
                        f"({notes['dropped']} dropped). Winner: {result['winner']}."
                    )
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

        if st.session_state.custom:
            banner("ok", "<strong>CUSTOM DATA ACTIVE</strong> Calibration-derived modules now use this upload.")
            cm = st.session_state.custom["metrics"]
            show = cm[["Model", "RMSE_Gy", "MAE_Gy", "R2", "LOO_RMSE_Gy", "LOO_R2"]].rename(
                columns={"RMSE_Gy": "RMSE", "MAE_Gy": "MAE", "R2": "R²",
                         "LOO_RMSE_Gy": "LOO RMSE", "LOO_R2": "LOO R²"}
            )
            st.dataframe(
                show.style.format({c: "{:.3f}" for c in ["RMSE", "MAE", "R²", "LOO RMSE", "LOO R²"]}),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("Validated dataset active. Upload a file to replace it for this session.")

    with tab_pred:
        st.caption(
            "Required columns: Id/Ig and I2d/Ig. Optional: Patient, Side, Fraction, Neck (cm). "
            "Predictions are clipped at 0 Gy."
        )
        pred_model_default = active_engine if active_engine in model_options else model_options[0]
        pcol1, pcol2 = st.columns([2, 1])
        with pcol2:
            pred_model = st.selectbox(
                "Engine",
                model_options,
                index=model_options.index(pred_model_default),
            )
        up2 = st.file_uploader("Sensor readings CSV or XLSX", type=["csv", "xlsx", "xls"], key="pred_upload")

        if up2 is not None:
            try:
                raw2 = read_upload(up2)
                st.dataframe(raw2.head(8), hide_index=True, width="stretch")
                st.caption(f"{len(raw2)} rows detected in {up2.name}")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

            if st.button("Run inference", type="primary"):
                try:
                    pat, notes = prepare_predictions(raw2)
                    est = engine_for(bundle, pred_model)
                    out = pat.copy()
                    out["Dose_Gy"] = np.clip(
                        est.predict(out[build_models()[pred_model]["features"]]), 0, None
                    )
                    out["Alert"] = out["Dose_Gy"] > ALERT_THRESHOLD_GY
                    if "Fraction" in out.columns:
                        out = out.sort_values(["Patient", "Side", "Fraction"]).reset_index(drop=True)
                        out["Cumulative_Gy"] = out.groupby(["Patient", "Side"])["Dose_Gy"].cumsum()
                    else:
                        out["Cumulative_Gy"] = out["Dose_Gy"].cumsum()
                    st.session_state.prediction = {
                        "rows": out,
                        "notes": notes,
                        "engine": pred_model,
                        "file": up2.name,
                    }
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

        pred = st.session_state.prediction
        if pred:
            out = pred["rows"]
            st.success(
                f"{len(out)} rows scored with {pred['engine']} "
                f"({pred['notes']['dropped']} dropped during cleaning)."
            )
            p1, p2, p3, p4 = st.columns(4)
            p1.markdown(metric_card("Rows", f"{len(out)}", pred["file"]), unsafe_allow_html=True)
            p2.markdown(metric_card("Mean dose", f"{out['Dose_Gy'].mean():.2f}", "Gy", "cy"), unsafe_allow_html=True)
            p3.markdown(metric_card("Peak dose", f"{out['Dose_Gy'].max():.2f}", "Gy", "am"), unsafe_allow_html=True)
            p4.markdown(metric_card("Spikes", f"{int(out['Alert'].sum())}", "> 8.0 Gy"), unsafe_allow_html=True)

            fig = go.Figure()
            if "Fraction" in out.columns and out["Patient"].nunique() * out["Side"].nunique() <= 8:
                palette = [CYAN, "#5d8cff", AMBER, PINK, "#9d7bff", "#6ee7b7"]
                for i, ((pt, sd), g) in enumerate(out.groupby(["Patient", "Side"])):
                    g = g.sort_values("Fraction")
                    fig.add_trace(
                        go.Scatter(
                            x=g["Fraction"],
                            y=g["Dose_Gy"],
                            mode="lines+markers",
                            name=f"{pt} · {sd}",
                            line=dict(width=2.4, color=palette[i % len(palette)]),
                            marker=dict(size=6, color=palette[i % len(palette)]),
                        )
                    )
                fig.update_xaxes(title_text="Fraction")
            else:
                fig.add_trace(
                    go.Bar(
                        x=np.arange(1, len(out) + 1),
                        y=out["Dose_Gy"],
                        marker_color="rgba(77,227,255,.6)",
                        name="Dose",
                    )
                )
                fig.update_xaxes(title_text="Reading")
            fig.add_hline(y=ALERT_THRESHOLD_GY, line=dict(color=PINK, dash="dot", width=1.3))
            fig.update_yaxes(title_text="Predicted dose (Gy)")
            st.plotly_chart(style_fig(fig, 380, "Uploaded readings · predicted dose"), width="stretch")

            show = out[
                [c for c in ["Patient", "Side", "Fraction", "ID_IG", "I2D_IG", "Dose_Gy", "Cumulative_Gy", "Alert"] if c in out.columns]
            ].copy()
            if "Alert" in show.columns:
                show["Alert"] = np.where(show["Alert"].astype(bool), "⚠ SPIKE", "OK")
            st.dataframe(
                show.rename(columns={"ID_IG": "I_D/I_G", "I2D_IG": "I_2D/I_G",
                                     "Dose_Gy": "Dose (Gy)", "Cumulative_Gy": "Cumulative (Gy)"}),
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "Download predictions CSV",
                data=show.to_csv(index=False).encode("utf-8"),
                file_name="dose_predictions.csv",
                mime="text/csv",
            )
        else:
            st.caption("No prediction yet. Upload a sensor file and press Run inference.")

st.markdown(
    f"""
    <div class="footer">
      SIX1022 · Group 8 · research prototype · not a medical device<br>
      validated engine {default_winner} · 5-fold RMSE
      {data['summary']['winner_metrics']['RMSE_Gy']:.2f} Gy · LOO RMSE
      {data['summary']['loo_metrics']['RMSE_Gy']:.2f} Gy · estimates clipped at 0 Gy
    </div>
    """,
    unsafe_allow_html=True,
)
