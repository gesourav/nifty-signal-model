"""
Script 22: morning_panel_v5 — extend panel_v4 with greek-ratio features
built from greek_snapshots.parquet (script 21).

New features at 10:30:
  Θ/Δ ratios (position quality for sellers):
    atm_ce_theta_delta, atm_pe_theta_delta,
    otm1_ce_theta_delta, otm1_pe_theta_delta
  Θ/ν ratios (theta vs vol risk):
    atm_ce_theta_vega, atm_pe_theta_vega,
    otm1_ce_theta_vega, otm1_pe_theta_vega
  Γ/ν ratio:
    atm_gamma_vega
  Directional gamma/vega skews (positive = call side building):
    otm1_gamma_skew, otm2_gamma_skew, otm1_vega_skew
  Chain magnitudes:
    chain_gamma_total, chain_theta_total, chain_vega_total,
    chain_vega_theta_abs_ratio (higher = vol-driven vs theta-driven regime)
  Gamma concentration (what fraction of chain gamma is near spot):
    gamma_conc_atm, gamma_conc_near (atm+otm1+otm2)

Morning-change features (09:15 → 10:30):
  chain_gamma_chg, chain_vega_chg, chain_theta_chg
  atm_theta_delta_ce_chg, atm_theta_delta_pe_chg
  otm1_gamma_skew_chg
  atm_iv_expansion  (atm_ce_iv + atm_pe_iv delta)
  otm1_ce_iv_chg, otm1_pe_iv_chg, otm1_iv_skew_chg

Output: research/outputs/morning_panel_v5.parquet
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
SNAP_PATH = os.path.join(OUT_DIR, "greek_snapshots.parquet")
PANEL_IN  = os.path.join(OUT_DIR, "morning_panel_v4.parquet")
PANEL_OUT = os.path.join(OUT_DIR, "morning_panel_v5.parquet")

EPS = 1e-9


def safe_ratio(num, den):
    """Compute num/den where den might be 0 or NaN."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.abs(den) > EPS, num / den, np.nan)
    return r


def per_snap_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-snapshot derived ratios."""
    d = df.copy()

    # Use magnitudes; theta is negative (decay), so |theta|/|delta|
    d["atm_ce_theta_delta"]  = safe_ratio(np.abs(d["atm_ce_theta"]),  np.abs(d["atm_ce_delta"]))
    d["atm_pe_theta_delta"]  = safe_ratio(np.abs(d["atm_pe_theta"]),  np.abs(d["atm_pe_delta"]))
    d["otm1_ce_theta_delta"] = safe_ratio(np.abs(d["otm1_ce_theta"]), np.abs(d["otm1_ce_delta"]))
    d["otm1_pe_theta_delta"] = safe_ratio(np.abs(d["otm1_pe_theta"]), np.abs(d["otm1_pe_delta"]))
    d["otm2_ce_theta_delta"] = safe_ratio(np.abs(d["otm2_ce_theta"]), np.abs(d["otm2_ce_delta"]))
    d["otm2_pe_theta_delta"] = safe_ratio(np.abs(d["otm2_pe_theta"]), np.abs(d["otm2_pe_delta"]))

    d["atm_ce_theta_vega"]  = safe_ratio(np.abs(d["atm_ce_theta"]),  d["atm_ce_vega"])
    d["atm_pe_theta_vega"]  = safe_ratio(np.abs(d["atm_pe_theta"]),  d["atm_pe_vega"])
    d["otm1_ce_theta_vega"] = safe_ratio(np.abs(d["otm1_ce_theta"]), d["otm1_ce_vega"])
    d["otm1_pe_theta_vega"] = safe_ratio(np.abs(d["otm1_pe_theta"]), d["otm1_pe_vega"])

    d["atm_gamma_vega"] = safe_ratio(d["atm_ce_gamma"] + d["atm_pe_gamma"],
                                     d["atm_ce_vega"] + d["atm_pe_vega"])

    # Directional skew: positive = calls richer / more responsive than puts
    d["otm1_gamma_skew"] = d["otm1_ce_gamma"] - d["otm1_pe_gamma"]
    d["otm2_gamma_skew"] = d["otm2_ce_gamma"] - d["otm2_pe_gamma"]
    d["otm1_vega_skew"]  = d["otm1_ce_vega"]  - d["otm1_pe_vega"]
    d["otm1_iv_skew"]    = d["otm1_pe_iv"]    - d["otm1_ce_iv"]  # fear proxy

    # Chain-level regime
    d["chain_vega_theta_abs_ratio"] = safe_ratio(d["chain_vega_total"],
                                                 np.abs(d["chain_theta_total"]))

    # Gamma concentration: fraction of chain gamma that sits at ATM, ATM+OTM1+OTM2
    atm_gamma_oi = (d["atm_ce_gamma"] * d["atm_ce_oi"]).fillna(0) + \
                   (d["atm_pe_gamma"] * d["atm_pe_oi"]).fillna(0)
    near_gamma_oi = atm_gamma_oi.copy()
    for k in ["otm1_ce", "otm1_pe", "otm2_ce", "otm2_pe"]:
        near_gamma_oi = near_gamma_oi + (d[f"{k}_gamma"] * d[f"{k}_oi"]).fillna(0)
    d["gamma_conc_atm"]  = safe_ratio(atm_gamma_oi, d["chain_gamma_total"])
    d["gamma_conc_near"] = safe_ratio(near_gamma_oi, d["chain_gamma_total"])

    # Itm vs otm vega imbalance (hints at where dealers absorb vol risk)
    itm_vega = d["itm1_ce_vega"].fillna(0) + d["itm1_pe_vega"].fillna(0)
    otm_vega = d["otm1_ce_vega"].fillna(0) + d["otm1_pe_vega"].fillna(0)
    d["itm_otm_vega_imb"] = safe_ratio(otm_vega - itm_vega, otm_vega + itm_vega)

    return d


def build_features(snap: pd.DataFrame) -> pd.DataFrame:
    """Pivot snapshots wide — date × (feature × time_label) — then derive."""
    snap = per_snap_ratios(snap)

    # Columns that represent per-snapshot metrics we want at 09:15 and 10:30
    level_cols = [
        "atm_ce_theta_delta", "atm_pe_theta_delta",
        "otm1_ce_theta_delta", "otm1_pe_theta_delta",
        "otm2_ce_theta_delta", "otm2_pe_theta_delta",
        "atm_ce_theta_vega", "atm_pe_theta_vega",
        "otm1_ce_theta_vega", "otm1_pe_theta_vega",
        "atm_gamma_vega",
        "otm1_gamma_skew", "otm2_gamma_skew", "otm1_vega_skew", "otm1_iv_skew",
        "chain_gamma_total", "chain_theta_total", "chain_vega_total",
        "chain_vega_theta_abs_ratio",
        "gamma_conc_atm", "gamma_conc_near",
        "itm_otm_vega_imb",
        "atm_ce_gamma", "atm_pe_gamma",
        "otm1_ce_iv", "otm1_pe_iv",
        "atm_ce_iv", "atm_pe_iv",
    ]
    # Note: several of these may not exist if snap is missing; we'll guard later

    avail = [c for c in level_cols if c in snap.columns]
    pivot = snap.pivot_table(
        index="date", columns="time_label", values=avail, aggfunc="first"
    )
    # flatten column MultiIndex -> single level: f"{feat}_{time_label}"
    pivot.columns = [f"{feat}_{t}" for feat, t in pivot.columns]
    pivot = pivot.reset_index()

    # Derive morning changes (1030 - 0915) for select metrics
    chg_spec = [
        "chain_gamma_total", "chain_theta_total", "chain_vega_total",
        "atm_ce_theta_delta", "atm_pe_theta_delta",
        "otm1_ce_theta_delta", "otm1_pe_theta_delta",
        "atm_ce_theta_vega", "atm_pe_theta_vega",
        "otm1_gamma_skew", "otm2_gamma_skew", "otm1_vega_skew", "otm1_iv_skew",
        "gamma_conc_atm", "gamma_conc_near",
        "atm_ce_iv", "atm_pe_iv", "otm1_ce_iv", "otm1_pe_iv",
    ]
    for c in chg_spec:
        a = f"{c}_0915"; b = f"{c}_1030"
        if a in pivot.columns and b in pivot.columns:
            pivot[f"{c}_chg"] = pivot[b] - pivot[a]

    # Composite: atm IV expansion — sum of ATM CE + PE IV drift
    if "atm_ce_iv_chg" in pivot.columns and "atm_pe_iv_chg" in pivot.columns:
        pivot["atm_iv_expansion"] = pivot["atm_ce_iv_chg"] + pivot["atm_pe_iv_chg"]

    return pivot


def main():
    snap = pd.read_parquet(SNAP_PATH)
    snap["date"] = pd.to_datetime(snap["date"])
    print(f"Greek snapshots: {snap.shape}, days {snap['date'].nunique()}")

    panel = pd.read_parquet(PANEL_IN)
    panel["date"] = pd.to_datetime(panel["date"])
    print(f"Morning panel v4: {panel.shape}")

    greek_feats = build_features(snap)
    print(f"Greek feature wide table: {greek_feats.shape}")

    merged = panel.merge(greek_feats, on="date", how="left")
    print(f"Merged panel: {merged.shape}")

    # quick diagnostic: how many NaN in key new features per day
    sample_cols = ["atm_ce_theta_delta_1030", "otm1_gamma_skew_1030",
                   "chain_gamma_total_chg", "gamma_conc_atm_1030"]
    for c in sample_cols:
        if c in merged.columns:
            print(f"  {c}: NaN={merged[c].isna().sum()}, "
                  f"mean={merged[c].mean():.4g}, std={merged[c].std():.4g}")

    merged.to_parquet(PANEL_OUT, index=False)
    print(f"\nWrote {PANEL_OUT}: {len(merged)} rows × {len(merged.columns)} cols")

    new_cols = [c for c in merged.columns if c not in panel.columns]
    print(f"New greek-ratio cols added: {len(new_cols)}")


if __name__ == "__main__":
    main()
