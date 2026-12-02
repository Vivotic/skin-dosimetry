from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

ACCENT = "#0F766E"
ACCENT_LIGHT = "#14B8A6"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#334155"
GRID = "#E2E8F0"


def styled(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50, b=70),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, Arial", size=12, color=SLATE),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def main() -> Path:
    metrics = pd.read_csv(OUT / "model_metrics.csv").drop(columns=["Best_Params"])
    scatter = pd.read_csv(OUT / "calibration_scatter.csv")
    curves = pd.read_csv(OUT / "calibration_curves.csv")
    doses = pd.read_csv(OUT / "patient_doses.csv")
    bilat = pd.read_csv(OUT / "bilateral_asymmetry.csv")
    corr = pd.read_csv(OUT / "shrinkage_correlation.csv")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    winner = summary["winner"]

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=scatter["ID_IG"], y=scatter["Dose"], mode="markers", name="LINAC points",
            marker=dict(size=8, color="rgba(51,65,85,.55)"),
        )
    )
    for name, color in ((winner, ACCENT_LIGHT), ("Polynomial (deg 2)", "#7C3AED")):
        c = curves[curves["Model"] == name]
        fig1.add_trace(
            go.Scatter(
                x=c["ID_IG"], y=c["Predicted_Dose_Gy"], mode="lines", name=name,
                line=dict(color=color, width=3),
            )
        )
    fig1.update_layout(xaxis_title="I_D / I_G", yaxis_title="Dose (Gy)", title="Calibration curves")
    f1 = styled(fig1, 440)

    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    for (pid, side), g in doses.groupby(["Patient", "Side"]):
        g = g.sort_values("Fraction")
        fig2.add_trace(
            go.Scatter(
                x=g["Fraction"], y=g["Cumulative_Gy"], mode="lines",
                name=f"P{pid} {side}",
                line=dict(width=2, dash="solid" if side == "Left" else "dot"),
            ),
            secondary_y=False,
        )
    fig2.update_layout(xaxis_title="Fraction", yaxis_title="Cumulative dose (Gy)", title="Cumulative surface dose")
    f2 = styled(fig2, 460)

    fig3 = go.Figure(
        go.Bar(
            x=bilat["Patient"].astype(str),
            y=bilat["Bilateral_Asymmetry_pct"],
            marker_color=[ACCENT_LIGHT, AMBER, "#7C3AED", RED][: len(bilat)],
            text=[f"{v:.1f}%" for v in bilat["Bilateral_Asymmetry_pct"]],
            textposition="outside",
        )
    )
    fig3.update_layout(xaxis_title="Patient", yaxis_title="Asymmetry (%)", title="Bilateral dose asymmetry")
    fig3.update_xaxes(type="category")
    f3 = styled(fig3, 360)

    fig4 = go.Figure()
    for pid, g in doses.groupby("Patient"):
        g = g.dropna(subset=["Neck_cm"]).drop_duplicates("Fraction").sort_values("Fraction")
        fig4.add_trace(
            go.Scatter(
                x=g["Cumulative_Gy"], y=g["Delta_cm"], mode="markers+lines",
                name=f"P{pid}", marker=dict(size=6),
            )
        )
    fig4.update_layout(
        xaxis_title="Cumulative dose (Gy)", yaxis_title="Neck shrinkage Δ (cm)",
        title="Anatomical shrinkage vs cumulative dose",
    )
    f4 = styled(fig4, 420)

    alerts = doses[doses["Alert"]].sort_values(["Patient", "Side", "Fraction"])
    alert_rows = "".join(
        f"<tr><td>{int(r.Patient)}</td><td>{r.Side}</td><td>{int(r.Fraction)}</td>"
        f"<td>{r.Dose_Gy:.2f}</td><td>{r.Cumulative_Gy:.2f}</td></tr>"
        for r in alerts.itertuples()
    )

    cards = "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for k, v, s in [
            ("RMSE", f"{summary['winner_metrics']['RMSE_Gy']:.3f}", "Gy · 5-fold CV"),
            ("MAE", f"{summary['winner_metrics']['MAE_Gy']:.3f}", "Gy · 5-fold CV"),
            ("R²", f"{summary['winner_metrics']['R2']:.3f}", "coefficient of determination"),
            ("LOO RMSE", f"{summary['loo_metrics']['RMSE_Gy']:.3f}", "Gy · leave-one-out"),
        ]
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Skin Dosimetry — Results</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@600&display=swap" rel="stylesheet">
<style>
body {{ margin:0; background:#F6F8FA; font-family:Inter,Arial,sans-serif; color:#0B1220; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:28px 22px 60px; }}
.hero {{ background:linear-gradient(115deg,#0B1220,#123044 55%,#0F766E 130%); color:#F8FAFC;
        border-radius:18px; padding:28px 32px; margin-bottom:20px; }}
.hero h1 {{ margin:0 0 8px; font-size:1.6rem; }}
.hero p {{ margin:0; color:#B6C6D4; }}
.cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:18px 0 6px; }}
.card {{ background:#fff; border:1px solid #E6EBF1; border-radius:14px; padding:15px 18px; }}
.card .k {{ font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:#64748B; font-weight:600; }}
.card .v {{ font-family:'JetBrains Mono',monospace; font-size:1.6rem; font-weight:600; margin-top:4px; }}
.card .s {{ font-size:.72rem; color:#94A3B8; }}
h2 {{ font-size:1.05rem; margin:28px 0 8px; }}
table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid #E6EBF1; border-radius:12px; overflow:hidden; font-size:.85rem; }}
th,td {{ padding:9px 12px; border-bottom:1px solid #EEF2F7; text-align:left; }}
th {{ background:#F1F5F9; font-size:.75rem; text-transform:uppercase; letter-spacing:.04em; color:#475569; }}
tr:last-child td {{ border-bottom:0; }}
.note {{ font-size:.78rem; color:#64748B; margin-top:6px; }}
.chart {{ background:#fff; border:1px solid #E6EBF1; border-radius:14px; padding:10px 12px; }}
.footer {{ color:#94A3B8; font-size:.72rem; text-align:center; margin-top:30px; }}
</style></head><body><div class="wrap">
<div class="hero">
  <h1>AI-Assisted Non-Destructive In Vivo Skin Dosimetry</h1>
  <p>Graphene Raman spectroscopy · NPC radiotherapy · LINAC 6 MV · {summary['n_calibration_samples']} calibration spectra</p>
</div>
<div class="cards">{cards}</div>
<h2>Model benchmark (5-fold CV)</h2>
{metrics.rename(columns={"RMSE_Gy": "RMSE (Gy)", "MAE_Gy": "MAE (Gy)", "R2": "R²", "LOO_RMSE_Gy": "LOO RMSE (Gy)", "LOO_MAE_Gy": "LOO MAE (Gy)", "LOO_R2": "LOO R²"})[["Model", "RMSE (Gy)", "MAE (Gy)", "R²", "LOO RMSE (Gy)", "LOO R²"]].to_html(index=False, border=0, float_format=lambda v: f"{v:.4f}")}
<div class="note">Winner: <b>{winner}</b>. 5-fold selects the engine; LOO is a robustness check. Predictions clipped at 0 Gy.
Bootstrap 95% RMSE CI {summary['bootstrap_ci']['RMSE_Gy'][0]:.2f}–{summary['bootstrap_ci']['RMSE_Gy'][1]:.2f} Gy; Bland–Altman bias {summary['diagnostics'][0]['Bias_Gy']:+.2f} Gy.</div>
<h2>Calibration response</h2><div class="chart">{pio.to_html(f1, include_plotlyjs="cdn", full_html=False)}</div>
<h2>Cumulative surface dose</h2><div class="chart">{pio.to_html(f2, include_plotlyjs=False, full_html=False)}</div>
<h2>Bilateral asymmetry</h2><div class="chart">{pio.to_html(f3, include_plotlyjs=False, full_html=False)}</div>
<h2>Anatomical shrinkage vs dose</h2><div class="chart">{pio.to_html(f4, include_plotlyjs=False, full_html=False)}</div>
<h2>Clinical safety alerts (&gt; 8.0 Gy/fraction)</h2>
<table><tr><th>Patient</th><th>Side</th><th>Fraction</th><th>Dose (Gy)</th><th>Cumulative (Gy)</th></tr>{alert_rows}</table>
<div class="footer">Research prototype — not a medical device. Dose estimates carry CV error of ±{summary['winner_metrics']['RMSE_Gy']:.2f} Gy.</div>
</div></body></html>"""

    path = OUT / "report.html"
    path.write_text(html, encoding="utf-8")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
