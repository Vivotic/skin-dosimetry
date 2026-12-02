from __future__ import annotations

import re

import numpy as np
import pandas as pd

ALIASES = {
    "idig": "ID_IG",
    "idoverig": "ID_IG",
    "idratio": "ID_IG",
    "idg": "ID_IG",
    "i2dig": "I2D_IG",
    "i2doverig": "I2D_IG",
    "i2dratio": "I2D_IG",
    "i2dg": "I2D_IG",
    "dose": "Dose",
    "doses": "Dose",
    "doses1": "Dose",
    "dosegy": "Dose",
    "absorbeddose": "Dose",
    "patient": "Patient",
    "patientid": "Patient",
    "pid": "Patient",
    "subject": "Patient",
    "side": "Side",
    "site": "Side",
    "fraction": "Fraction",
    "fractionno": "Fraction",
    "fractionnumber": "Fraction",
    "fx": "Fraction",
    "neckcm": "Neck_cm",
    "neck": "Neck_cm",
    "neckcircumference": "Neck_cm",
    "circumference": "Neck_cm",
}

REQUIRED_CAL = ("Dose", "ID_IG", "I2D_IG")
REQUIRED_PRED = ("ID_IG", "I2D_IG")


def _key(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        alias = ALIASES.get(_key(col))
        if alias and alias not in mapping.values():
            mapping[col] = alias
    return df.rename(columns=mapping)


def read_upload(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(uploaded)
        except UnicodeDecodeError:
            uploaded.seek(0)
            return pd.read_csv(uploaded, encoding="latin-1")
    uploaded.seek(0)
    return pd.read_excel(uploaded)


def with_physics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ID_IG"] = pd.to_numeric(out["ID_IG"], errors="coerce")
    out["I2D_IG"] = pd.to_numeric(out["I2D_IG"], errors="coerce")
    out = out.dropna(subset=["ID_IG", "I2D_IG"])
    out = out[out["ID_IG"] > 0]
    out["La_nm"] = 19.22 / out["ID_IG"]
    out["Inv_La_nm"] = 1.0 / out["La_nm"]
    out["N_D"] = 1.8e14 / (out["La_nm"] ** 2)
    return out.reset_index(drop=True)


def prepare_calibration(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = normalize_columns(df)
    missing = [c for c in REQUIRED_CAL if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing calibration column(s): "
            + ", ".join(missing)
            + ". Expected aliases of Dose, Id/Ig and I2d/Ig."
        )
    notes = {"rows_in": int(len(df))}
    work = df[list(REQUIRED_CAL)].copy()
    work["Dose"] = pd.to_numeric(work["Dose"], errors="coerce")
    work = work.dropna(subset=["Dose"])
    cal = with_physics(work)
    if len(cal) < 10:
        raise ValueError(
            f"Only {len(cal)} usable rows after cleaning; at least 10 calibration spectra are required."
        )
    notes["rows_used"] = int(len(cal))
    notes["dropped"] = int(notes["rows_in"] - len(cal))
    notes["dose_range"] = [float(cal["Dose"].min()), float(cal["Dose"].max())]
    return cal, notes


def prepare_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = normalize_columns(df)
    missing = [c for c in REQUIRED_PRED if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing prediction column(s): "
            + ", ".join(missing)
            + ". Expected aliases of Id/Ig and I2d/Ig."
        )
    notes = {"rows_in": int(len(df))}
    keep = ["ID_IG", "I2D_IG"]
    for extra in ("Patient", "Side", "Fraction", "Neck_cm"):
        if extra in df.columns:
            keep.append(extra)
    work = df[keep].copy()
    out = with_physics(work)
    if "Fraction" in out.columns:
        out["Fraction"] = pd.to_numeric(out["Fraction"], errors="coerce")
        out = out.dropna(subset=["Fraction"])
        out["Fraction"] = out["Fraction"].astype(int)
    if "Patient" not in out.columns:
        out["Patient"] = "Uploaded"
    if "Side" not in out.columns:
        out["Side"] = "-"
    if "Neck_cm" in out.columns:
        out["Neck_cm"] = pd.to_numeric(out["Neck_cm"], errors="coerce")
    if out.empty:
        raise ValueError("No usable rows after cleaning. Check that the ratio columns are numeric.")
    notes["rows_used"] = int(len(out))
    notes["dropped"] = int(notes["rows_in"] - len(out))
    return out.reset_index(drop=True), notes
