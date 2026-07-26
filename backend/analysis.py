"""
Deterministic pandas/numpy spine for the Site Engagement Funnel Analysis.

This module owns EVERY number. The LLM layer (agent.py) only reads the dict this
produces and turns it into prose -- it never computes or invents a figure.

Pipeline (fixed order, gates are blocking):
  STEP 0  Metric-integrity gate: is projected_enrolls observed or derived?
  STEP 1  Data-integrity gate: shape, nulls, monotonicity, grain.
  STEP 2  Contribution analysis (concentration risk).
  STEP 3  Funnel at three grains (pooled / per-site / site x week).
  STEP 4  Zero-target segmentation (actionable vs benign zeros).
  STEP 5  Anomaly / spike scan (organic vs artifact).
  STEP 6  Driver analysis: within-site fixed effects, one lever per regression.
  STEP 7  Correlation heatmap.
  STEP 8  Effort vs outcome.
  STEP 9  Good vs bad benchmark (median split).
  STEP 10 Trend / trajectory per site.

Canonical funnel order (nested, monotone):
  qualified_applies -> total_convos -> svb_patients -> projected_enrolls
patients_called is a side metric (convos can exceed calls via inbound/messages).
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Config / constants
# ---------------------------------------------------------------------------

SITE_COL = "clinical_location_name"
WEEK_COL = "week"
TARGET = "projected_enrolls"

FUNNEL_ORDER = ["qualified_applies", "total_convos", "svb_patients", TARGET]

# Levers considered in the within-site fixed-effects driver analysis (STEP 6).
CANDIDATE_LEVERS = [
    "qualified_applies",
    "convo_rate",
    "convo_to_svb_rate",
    "avg_time_to_call",
    "touchpoints_per_patient",
    "calls_per_patient",
    "messages_per_patient",
    "avg_days_to_sv",
]

# Operational metrics compared good-vs-bad (STEP 9).
OPS_METRICS = [
    "convo_rate",
    "convo_to_svb_rate",
    "avg_time_to_call",
    "touchpoints_per_patient",
    "calls_per_patient",
    "avg_days_to_sv",
]

# Chart theming -- dark palette to match the web UI.
_BG = "#0f1420"
_FG = "#e6e9f0"
_GRID = "#2a3346"
_ACCENT = "#5b8def"
_POS = "#3fb950"
_NEG = "#f85149"
_MUTED = "#8b98b0"

_SITE_PALETTE = ["#5b8def", "#3fb950", "#f0883e", "#bc6ff1", "#f85149"]


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                facecolor=_BG, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def _style_ax(ax, title=None):
    ax.set_facecolor(_BG)
    for spine in ax.spines.values():
        spine.set_color(_GRID)
    ax.tick_params(colors=_FG, labelsize=8)
    ax.xaxis.label.set_color(_FG)
    ax.yaxis.label.set_color(_FG)
    if title:
        ax.set_title(title, color=_FG, fontsize=11, pad=10)
    ax.grid(True, color=_GRID, linewidth=0.5, alpha=0.6)


def _new_fig(w=7.2, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(_BG)
    return fig, ax


def _r(x, n=4):
    """Round for JSON, turning NaN/inf into None so the frontend renders cleanly."""
    if x is None:
        return None
    try:
        if isinstance(x, (float, np.floating)):
            if not np.isfinite(x):
                return None
            return round(float(x), n)
        if isinstance(x, (int, np.integer)):
            return int(x)
    except Exception:
        return None
    return x


# ---------------------------------------------------------------------------
# OLS helper (numpy) -- returns coef, standard errors, t-stats.
# ---------------------------------------------------------------------------

def _ols(y: np.ndarray, X: np.ndarray, dof: int | None = None):
    """Ordinary least squares. X must include its own intercept column if wanted.

    Returns (beta, se, t, resid). dof override lets us use the fixed-effects
    degrees of freedom (n - n_sites - 1) per the spec instead of n - k.
    """
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    used_dof = dof if dof is not None else max(n - k, 1)
    sigma2 = float(resid @ resid) / used_dof if used_dof > 0 else np.nan
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(xtx_inv) * sigma2)
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    return beta, se, t, resid


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Site data")
    df.columns = [str(c).strip() for c in df.columns]
    # Normalise week to a sortable date + a short label.
    df[WEEK_COL] = pd.to_datetime(df[WEEK_COL], utc=True, errors="coerce")
    df = df.sort_values([SITE_COL, WEEK_COL]).reset_index(drop=True)
    df["week_label"] = df[WEEK_COL].dt.strftime("%m-%d")
    return df


# ===========================================================================
# STEP 0 -- Metric-integrity gate (BLOCKING)
# ===========================================================================

def step0_metric_integrity(df: pd.DataFrame) -> Dict[str, Any]:
    d = df.copy()
    svb = d["svb_patients"].astype(float)
    tgt = d[TARGET].astype(float)

    prod_rate = svb * d["convo_to_svb_rate"].fillna(0).astype(float)
    prod_days = svb * d["avg_days_to_sv"].fillna(0).astype(float)

    def corr(a, b):
        if a.std() == 0 or b.std() == 0:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])

    corr_svb = corr(tgt, svb)
    corr_prod_rate = corr(tgt, prod_rate)
    corr_prod_days = corr(tgt, prod_days)

    def r2(x):
        X = np.column_stack([np.ones(len(x)), x.values])
        beta, _, _, resid = _ols(tgt.values, X)
        ss_res = float(resid @ resid)
        ss_tot = float(((tgt - tgt.mean()) ** 2).sum())
        return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    r2_svb = r2(svb)
    r2_prod_rate = r2(prod_rate)

    entangled = ["svb_patients"]
    target_derived = bool(
        (np.isfinite(r2_prod_rate) and r2_prod_rate >= 0.98)
        or (np.isfinite(corr_prod_rate) and corr_prod_rate >= 0.99)
    )
    if target_derived:
        # convo_to_svb_rate participates in the near-deterministic product term.
        entangled = ["svb_patients", "convo_to_svb_rate"]

    return {
        "corr_target_svb": _r(corr_svb),
        "corr_target_svb_x_convo_to_svb_rate": _r(corr_prod_rate),
        "corr_target_svb_x_avg_days_to_sv": _r(corr_prod_days),
        "r2_target_on_svb": _r(r2_svb),
        "r2_target_on_svb_x_convo_to_svb_rate": _r(r2_prod_rate),
        "TARGET_DERIVED": target_derived,
        "entangled_columns": entangled,
    }


# ===========================================================================
# STEP 1 -- Data-integrity gate (BLOCKING)
# ===========================================================================

def step1_data_integrity(df: pd.DataFrame) -> Dict[str, Any]:
    d = df
    nulls = {c: int(d[c].isna().sum()) for c in d.columns if c != "week_label"}

    # Monotonicity across the canonical funnel order, per row.
    stages = FUNNEL_ORDER
    viol = {}
    for a, b in zip(stages[:-1], stages[1:]):
        # b should be <= a (nested funnel). projected_enrolls is a modeled float
        # so we only structurally test the count stages.
        if b == TARGET:
            continue
        bad = int((d[b].astype(float) > d[a].astype(float)).sum())
        viol[f"{b}_gt_{a}"] = bad

    # Explicit side-metric test: total_convos vs patients_called.
    convos_gt_called = int((d["total_convos"].astype(float)
                            > d["patients_called"].astype(float)).sum())

    # Grain: triallocationid 1:1 with site name?
    grain = (d.groupby(SITE_COL)["triallocationid"].nunique() == 1).all()
    grain = bool(grain) and (
        d.groupby("triallocationid")[SITE_COL].nunique() == 1).all()

    return {
        "shape": [int(d.shape[0]), int(d.shape[1] - 1)],  # minus week_label helper
        "unique_sites": int(d[SITE_COL].nunique()),
        "unique_weeks": int(d[WEEK_COL].nunique()),
        "nulls_per_column": nulls,
        "target_zero_count": int((d[TARGET].astype(float) == 0).sum()),
        "monotonicity_violations": viol,
        "total_convos_gt_patients_called_count": convos_gt_called,
        "triallocation_1to1_with_site": bool(grain),
        "note_patients_called": (
            "patients_called is NOT a strict funnel stage; total_convos exceeds "
            "patients_called in %d rows via inbound/messages, so it is treated as "
            "a side metric." % convos_gt_called
        ),
    }


# ===========================================================================
# STEP 2 -- Contribution analysis
# ===========================================================================

def step2_contribution(df: pd.DataFrame) -> Dict[str, Any]:
    d = df
    totals = d.groupby(SITE_COL)[TARGET].sum().sort_values(ascending=False)
    grand = float(totals.sum())
    shares = (totals / grand * 100) if grand > 0 else totals * 0

    # Weekly share matrix (site x week share of that week's total).
    piv = d.pivot_table(index=SITE_COL, columns="week_label",
                        values=TARGET, aggfunc="sum").fillna(0)
    week_tot = piv.sum(axis=0).replace(0, np.nan)
    week_share = (piv.div(week_tot, axis=1) * 100).fillna(0)

    # Cumulative rank vs recent (last week) rank -- detect shifting contribution.
    last_week = sorted(d["week_label"].unique())[-1]
    recent = d[d["week_label"] == last_week].groupby(SITE_COL)[TARGET].sum()
    cum_rank = totals.rank(ascending=False, method="min")
    recent_rank = recent.reindex(totals.index).fillna(0).rank(
        ascending=False, method="min")
    shifting = [s for s in totals.index
                if int(cum_rank[s]) != int(recent_rank[s])]

    # ---- Charts ----
    # (a) horizontal bar of totals
    fig, ax = _new_fig(7.2, 3.6)
    _style_ax(ax, "Cumulative projected enrollment by site")
    yl = list(totals.index)[::-1]
    vals = list(totals.values)[::-1]
    ax.barh(yl, vals, color=_ACCENT)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.2f}", va="center", color=_FG, fontsize=8)
    ax.set_xlabel("projected_enrolls (modeled, summed)")
    fig_totals = _fig_to_b64(fig)

    # (b) stacked weekly-share bar
    fig, ax = _new_fig(7.2, 3.8)
    _style_ax(ax, "Each site's share of weekly projected enrollment (%)")
    weeks = list(week_share.columns)
    bottom = np.zeros(len(weeks))
    for i, site in enumerate(week_share.index):
        vals = week_share.loc[site].values
        ax.bar(weeks, vals, bottom=bottom,
               color=_SITE_PALETTE[i % len(_SITE_PALETTE)],
               label=site.split()[0])
        bottom += vals
    ax.set_ylabel("% of week total")
    ax.legend(fontsize=7, facecolor=_BG, edgecolor=_GRID,
              labelcolor=_FG, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))
    fig_stack = _fig_to_b64(fig)

    return {
        "totals": {s: _r(v) for s, v in totals.items()},
        "grand_total": _r(grand),
        "shares_pct": {s: _r(v) for s, v in shares.items()},
        "top_contributor": totals.index[0],
        "top_contributor_pct": _r(float(shares.iloc[0])),
        "recent_week": last_week,
        "shifting_sites": shifting,
        "figures": {"totals": fig_totals, "weekly_share": fig_stack},
    }


# ===========================================================================
# STEP 3 -- Funnel at three grains
# ===========================================================================

def step3_funnel(df: pd.DataFrame) -> Dict[str, Any]:
    d = df
    stages = ["qualified_applies", "total_convos", "svb_patients"]
    pooled = {s: float(d[s].sum()) for s in stages}

    conv = {}
    keys = list(pooled.keys())
    for a, b in zip(keys[:-1], keys[1:]):
        conv[f"{a}->{b}"] = (pooled[b] / pooled[a] * 100) if pooled[a] else np.nan
    # Biggest drop = smallest conversion %.
    bottleneck = min(conv, key=lambda k: conv[k]) if conv else None

    per_site = d.groupby(SITE_COL)[stages].agg(["mean", "median"]).round(2)
    per_site_out = {}
    for site in per_site.index:
        per_site_out[site] = {
            s: {"mean": _r(per_site.loc[site, (s, "mean")]),
                "median": _r(per_site.loc[site, (s, "median")])}
            for s in stages
        }

    # site x week applies->svb rate
    d = d.copy()
    d["applies_to_svb"] = np.where(
        d["qualified_applies"] > 0,
        d["svb_patients"] / d["qualified_applies"], np.nan)

    # ---- Chart (a): pooled funnel bars ----
    fig, ax = _new_fig(7.2, 3.6)
    _style_ax(ax, "Pooled funnel (summed across all site-weeks)")
    labels = keys
    vals = [pooled[k] for k in keys]
    ax.bar(labels, vals, color=[_ACCENT, "#6f9ff0", "#3fb950"])
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", color=_FG, fontsize=9)
    ax.set_ylabel("count")
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(12)
    fig_pooled = _fig_to_b64(fig)

    # ---- Chart (b): applies->svb rate over time per site ----
    fig, ax = _new_fig(7.2, 3.8)
    _style_ax(ax, "applies→SVB conversion over time, by site")
    for i, (site, g) in enumerate(d.groupby(SITE_COL)):
        g = g.sort_values(WEEK_COL)
        ax.plot(g["week_label"], g["applies_to_svb"] * 100,
                marker="o", markersize=4,
                color=_SITE_PALETTE[i % len(_SITE_PALETTE)],
                label=site.split()[0])
    ax.set_ylabel("applies→SVB (%)")
    ax.legend(fontsize=7, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig_rate = _fig_to_b64(fig)

    return {
        "pooled_stage_totals": {k: _r(v) for k, v in pooled.items()},
        "pooled_conversion_pct": {k: _r(v) for k, v in conv.items()},
        "bottleneck_step": bottleneck,
        "bottleneck_pct": _r(conv[bottleneck]) if bottleneck else None,
        "per_site": per_site_out,
        "figures": {"pooled": fig_pooled, "rate_over_time": fig_rate},
    }


# ===========================================================================
# STEP 4 -- Zero-target segmentation
# ===========================================================================

def step4_zero_segmentation(df: pd.DataFrame) -> Dict[str, Any]:
    d = df
    zeros = d[d[TARGET].astype(float) == 0].copy()
    n_zero = len(zeros)

    # Which stage zeroed out?
    svb_zero = int((zeros["svb_patients"] == 0).sum())
    convo_zero = int((zeros["total_convos"] == 0).sum())

    # Split at median of qualified_applies across the WHOLE dataset (stated param).
    med_applies = float(d["qualified_applies"].median())
    zeros["segment"] = np.where(
        zeros["qualified_applies"] >= med_applies,
        "high_demand_zero", "low_demand_zero")

    actionable = zeros[zeros["segment"] == "high_demand_zero"][
        [SITE_COL, "week_label", "qualified_applies", "total_convos",
         "svb_patients"]]
    actionable_rows = [
        {"site": r[SITE_COL], "week": r["week_label"],
         "qualified_applies": int(r["qualified_applies"]),
         "total_convos": int(r["total_convos"]),
         "svb_patients": int(r["svb_patients"])}
        for _, r in actionable.iterrows()
    ]

    # ---- Chart: applies vs convos for zero rows, colored by segment ----
    fig, ax = _new_fig(7.2, 3.8)
    _style_ax(ax, "Zero-enrollment rows: demand vs contact (split at median applies)")
    for seg, color in [("high_demand_zero", _NEG), ("low_demand_zero", _MUTED)]:
        s = zeros[zeros["segment"] == seg]
        ax.scatter(s["qualified_applies"], s["total_convos"],
                   c=color, s=60, label=seg, edgecolors="#0b0f18")
        for _, r in s.iterrows():
            ax.annotate(f'{r[SITE_COL].split()[0]} {r["week_label"]}',
                        (r["qualified_applies"], r["total_convos"]),
                        fontsize=6, color=_FG, xytext=(4, 3),
                        textcoords="offset points")
    ax.axvline(med_applies, color=_ACCENT, ls="--", lw=1,
               label=f"median applies = {med_applies:.0f}")
    ax.set_xlabel("qualified_applies")
    ax.set_ylabel("total_convos")
    ax.legend(fontsize=7, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
    fig_zero = _fig_to_b64(fig)

    return {
        "n_zero_rows": n_zero,
        "svb_zero_among_zeros": svb_zero,
        "convo_zero_among_zeros": convo_zero,
        "median_applies_threshold": _r(med_applies),
        "actionable_zero_rows": actionable_rows,
        "n_actionable": len(actionable_rows),
        "figures": {"zero_scatter": fig_zero},
    }


# ===========================================================================
# STEP 5 -- Anomaly / spike scan
# ===========================================================================

def step5_spikes(df: pd.DataFrame) -> Dict[str, Any]:
    d = df.sort_values([SITE_COL, WEEK_COL]).copy()
    d["tgt_wow"] = d.groupby(SITE_COL)[TARGET].diff()
    d["svb_wow"] = d.groupby(SITE_COL)["svb_patients"].diff()

    top = d.reindex(d["tgt_wow"].abs().sort_values(ascending=False).index).head(5)
    spikes = []
    for _, r in top.iterrows():
        if pd.isna(r["tgt_wow"]):
            continue
        organic = (not pd.isna(r["svb_wow"])) and (
            np.sign(r["svb_wow"]) == np.sign(r["tgt_wow"]) and r["svb_wow"] != 0)
        spikes.append({
            "site": r[SITE_COL], "week": r["week_label"],
            "target_wow": _r(float(r["tgt_wow"])),
            "svb_wow": _r(float(r["svb_wow"])),
            "classification": "organic" if organic else "artifact",
        })

    # ---- Chart ----
    fig, ax = _new_fig(7.2, 3.6)
    _style_ax(ax, "Top |WoW| jumps in projected enrollment vs SVB movement")
    labels = [f'{s["site"].split()[0]}\n{s["week"]}' for s in spikes]
    x = np.arange(len(spikes))
    w = 0.38
    ax.bar(x - w/2, [s["target_wow"] for s in spikes], w,
           label="Δ projected_enrolls", color=_ACCENT)
    ax.bar(x + w/2, [s["svb_wow"] or 0 for s in spikes], w,
           label="Δ svb_patients", color=_POS)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.axhline(0, color=_GRID, lw=1)
    ax.legend(fontsize=7, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
    fig_spike = _fig_to_b64(fig)

    return {"top_spikes": spikes, "figures": {"spikes": fig_spike}}


# ===========================================================================
# STEP 6 -- Driver analysis: within-site fixed effects (one lever per model)
# ===========================================================================

def step6_drivers(df: pd.DataFrame, entangled: List[str]) -> Dict[str, Any]:
    d = df.copy()
    n_sites = d[SITE_COL].nunique()

    levers = [l for l in CANDIDATE_LEVERS if l not in entangled]
    excluded = [l for l in CANDIDATE_LEVERS if l in entangled]

    results = []
    for lever in levers:
        sub = d[[SITE_COL, lever, TARGET]].copy()
        # Fill lever NaNs (e.g. avg_days_to_sv blank when no SVB) with site mean,
        # then global mean, so demeaning is well-defined.
        sub[lever] = sub.groupby(SITE_COL)[lever].transform(
            lambda s: s.fillna(s.mean()))
        sub[lever] = sub[lever].fillna(sub[lever].mean())

        # Within-site demeaning of BOTH lever and target.
        sub["x_dm"] = sub[lever] - sub.groupby(SITE_COL)[lever].transform("mean")
        sub["y_dm"] = sub[TARGET] - sub.groupby(SITE_COL)[TARGET].transform("mean")

        x = sub["x_dm"].values
        y = sub["y_dm"].values
        sd = x.std(ddof=0)
        if sd == 0:
            results.append({"lever": lever, "beta_per_sd": None,
                            "t": None, "note": "no within-site variation"})
            continue
        # Standardize lever to +1 SD units (demeaned target left in native units).
        x_std = x / sd
        X = np.column_stack([x_std])  # no intercept: already demeaned
        dof = len(y) - n_sites - 1
        beta, se, t, _ = _ols(y, X, dof=dof)
        b, tv = float(beta[0]), float(t[0])
        results.append({
            "lever": lever,
            "beta_per_sd": _r(b),
            "t": _r(tv, 2),
            "significant": bool(abs(tv) > 2),
            "sig_mark": "***" if abs(tv) > 2.8 else ("**" if abs(tv) > 2 else ""),
        })

    ranked = sorted(
        [r for r in results if r.get("beta_per_sd") is not None],
        key=lambda r: abs(r["beta_per_sd"]), reverse=True)

    # ---- Chart ----
    fig, ax = _new_fig(7.2, 4.2)
    _style_ax(ax, "Within-site standardized β per +1 SD (one regression per lever)")
    rr = ranked[::-1]
    names = [r["lever"] for r in rr]
    betas = [r["beta_per_sd"] for r in rr]
    colors = [_POS if b >= 0 else _NEG for b in betas]
    ax.barh(names, betas, color=colors)
    for i, r in enumerate(rr):
        ax.text(r["beta_per_sd"], i,
                f'  t={r["t"]}{r["sig_mark"]}', va="center",
                color=_FG, fontsize=7)
    ax.axvline(0, color=_GRID, lw=1)
    ax.set_xlabel("Δ projected_enrolls per +1 SD of lever (within-site)")
    fig_drivers = _fig_to_b64(fig)

    return {
        "dof": int(len(d) - n_sites - 1),
        "n_sites": int(n_sites),
        "excluded_entangled": excluded,
        "levers_ranked": ranked,
        "figures": {"drivers": fig_drivers},
    }


# ===========================================================================
# STEP 7 -- Correlation heatmap
# ===========================================================================

def step7_corr(df: pd.DataFrame) -> Dict[str, Any]:
    cols = ["qualified_applies", "patients_called", "total_calls", "convo_rate",
            "total_convos", "touchpoints_per_patient", "convo_to_svb_rate",
            "avg_time_to_call", "avg_days_to_sv", "svb_patients", TARGET]
    d = df[cols].copy()
    corr = d.corr(numeric_only=True)

    fig, ax = _new_fig(7.6, 6.4)
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=7, color=_FG)
    ax.set_yticklabels(cols, fontsize=7, color=_FG)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=6, color="#0b0f18" if abs(v) > 0.5 else _FG)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors=_FG, labelsize=7)
    ax.set_title("Pearson correlation (directional only at this n)",
                 color=_FG, fontsize=11, pad=10)
    fig_corr = _fig_to_b64(fig)

    tgt_corr = corr[TARGET].drop(TARGET).sort_values(ascending=False)
    return {
        "target_correlations": {k: _r(v) for k, v in tgt_corr.items()},
        "figures": {"heatmap": fig_corr},
    }


# ===========================================================================
# STEP 8 -- Effort vs outcome
# ===========================================================================

def step8_effort(df: pd.DataFrame) -> Dict[str, Any]:
    d = df.dropna(subset=["convo_to_svb_rate"]).copy()
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    fig.patch.set_facecolor(_BG)
    for ax, lever in zip(axes, ["avg_time_to_call", "touchpoints_per_patient"]):
        _style_ax(ax, f"{lever} vs convo_to_svb_rate")
        x = d[lever].values.astype(float)
        y = d["convo_to_svb_rate"].values.astype(float)
        for i, (site, g) in enumerate(d.groupby(SITE_COL)):
            ax.scatter(g[lever], g["convo_to_svb_rate"], s=40,
                       color=_SITE_PALETTE[i % len(_SITE_PALETTE)],
                       label=site.split()[0], edgecolors="#0b0f18")
        # fitted slope + r
        if x.std() > 0:
            b1, b0 = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, b0 + b1 * xs, color=_FG, lw=1.2, ls="--")
            r = float(np.corrcoef(x, y)[0, 1])
            ax.text(0.03, 0.95, f"slope={b1:.4f}\nr={r:.2f}",
                    transform=ax.transAxes, va="top", color=_FG, fontsize=8)
            out[lever] = {"slope": _r(b1), "r": _r(r)}
        ax.set_xlabel(lever)
        ax.set_ylabel("convo_to_svb_rate")
    axes[1].legend(fontsize=6, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG,
                   ncol=2, loc="upper right")
    fig.tight_layout()
    fig_effort = _fig_to_b64(fig)
    return {"fits": out, "figures": {"effort": fig_effort}}


# ===========================================================================
# STEP 9 -- Good vs bad benchmark (median split)
# ===========================================================================

def step9_benchmark(df: pd.DataFrame) -> Dict[str, Any]:
    d = df
    site_tot = d.groupby(SITE_COL)[TARGET].sum()
    thresh = float(site_tot.median())
    good = site_tot[site_tot >= thresh].index.tolist()
    bad = site_tot[site_tot < thresh].index.tolist()

    d2 = d.copy()
    d2["group"] = np.where(d2[SITE_COL].isin(good), "good", "bad")
    grp = d2.groupby("group")[OPS_METRICS].mean()

    comparison = {}
    for m in OPS_METRICS:
        g = float(grp.loc["good", m]) if "good" in grp.index else np.nan
        b = float(grp.loc["bad", m]) if "bad" in grp.index else np.nan
        rel = abs(g - b) / (abs(b) + 1e-9) if np.isfinite(b) else np.nan
        comparison[m] = {"good_mean": _r(g), "bad_mean": _r(b),
                         "rel_gap": _r(rel)}
    # Separating = largest relative gaps.
    ranked = sorted(comparison.items(),
                    key=lambda kv: (kv[1]["rel_gap"] or 0), reverse=True)
    separating = [k for k, _ in ranked[:3]]
    similar = [k for k, _ in ranked[-2:]]

    # ---- Chart: grouped bar of normalized means ----
    fig, ax = _new_fig(8.0, 4.0)
    _style_ax(ax, f"Good vs bad site means (split at median total = {thresh:.2f})")
    x = np.arange(len(OPS_METRICS))
    w = 0.38
    gv = [comparison[m]["good_mean"] for m in OPS_METRICS]
    bv = [comparison[m]["bad_mean"] for m in OPS_METRICS]
    # normalize each metric to its max for shared axis
    norm = [max(abs(a or 0), abs(c or 0), 1e-9) for a, c in zip(gv, bv)]
    ax.bar(x - w/2, [((a or 0)/n) for a, n in zip(gv, norm)], w,
           label="good", color=_POS)
    ax.bar(x + w/2, [((c or 0)/n) for c, n in zip(bv, norm)], w,
           label="bad", color=_NEG)
    ax.set_xticks(x)
    ax.set_xticklabels(OPS_METRICS, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("group mean (normalized per metric)")
    ax.legend(fontsize=8, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG)
    fig_bench = _fig_to_b64(fig)

    return {
        "median_total_threshold": _r(thresh),
        "good_sites": good,
        "bad_sites": bad,
        "comparison": comparison,
        "separating_metrics": separating,
        "similar_metrics": similar,
        "figures": {"benchmark": fig_bench},
    }


# ===========================================================================
# STEP 10 -- Trend / trajectory per site
# ===========================================================================

def step10_trends(df: pd.DataFrame, step2: Dict[str, Any]) -> Dict[str, Any]:
    d = df.sort_values([SITE_COL, WEEK_COL]).copy()
    slopes = {}
    fig, ax = _new_fig(7.6, 4.2)
    _style_ax(ax, "projected_enrolls trajectory per site (with fitted slope)")
    for i, (site, g) in enumerate(d.groupby(SITE_COL)):
        g = g.sort_values(WEEK_COL)
        t = np.arange(len(g))
        y = g[TARGET].values.astype(float)
        b1, b0 = np.polyfit(t, y, 1)
        slopes[site] = float(b1)
        c = _SITE_PALETTE[i % len(_SITE_PALETTE)]
        ax.plot(g["week_label"], y, marker="o", markersize=4, color=c,
                label=f'{site.split()[0]} ({b1:+.2f}/wk)')
        ax.plot(g["week_label"], b0 + b1 * t, color=c, lw=1, ls="--", alpha=0.6)
    ax.set_ylabel("projected_enrolls")
    ax.legend(fontsize=7, facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig_trend = _fig_to_b64(fig)

    rising = sorted([s for s, v in slopes.items() if v > 0],
                    key=lambda s: slopes[s], reverse=True)
    dying = sorted([s for s, v in slopes.items() if v < 0],
                   key=lambda s: slopes[s])

    # Reconcile: a site with high cumulative share but negative slope.
    shares = step2["shares_pct"]
    conflict = []
    for s in slopes:
        share = shares.get(s, 0) or 0
        if slopes[s] < 0 and share >= (100.0 / max(len(slopes), 1)):
            conflict.append({"site": s, "slope_per_wk": _r(slopes[s]),
                             "cum_share_pct": _r(share)})

    return {
        "slopes_per_week": {s: _r(v) for s, v in slopes.items()},
        "rising_sites": rising,
        "dying_sites": dying,
        "steepest_decline_site": dying[0] if dying else None,
        "share_vs_trend_conflicts": conflict,
        "figures": {"trends": fig_trend},
    }


# ===========================================================================
# Orchestrator
# ===========================================================================

def run_full_analysis(path: str) -> Dict[str, Any]:
    df = load_data(path)
    s0 = step0_metric_integrity(df)
    s1 = step1_data_integrity(df)
    s2 = step2_contribution(df)
    s3 = step3_funnel(df)
    s4 = step4_zero_segmentation(df)
    s5 = step5_spikes(df)
    s6 = step6_drivers(df, entangled=s0["entangled_columns"])
    s7 = step7_corr(df)
    s8 = step8_effort(df)
    s9 = step9_benchmark(df)
    s10 = step10_trends(df, s2)

    return {
        "meta": {
            "rows": int(df.shape[0]),
            "sites": int(df[SITE_COL].nunique()),
            "weeks": int(df[WEEK_COL].nunique()),
            "funnel_order": FUNNEL_ORDER,
            "unit_of_analysis": "one row per site x week",
        },
        "step0": s0, "step1": s1, "step2": s2, "step3": s3, "step4": s4,
        "step5": s5, "step6": s6, "step7": s7, "step8": s8, "step9": s9,
        "step10": s10,
    }


def split_numbers_and_figures(result: Dict[str, Any]):
    """Return (numbers_only, figures) so the LLM prompt never carries base64 blobs."""
    figures = {}
    numbers = json.loads(json.dumps(result))  # deep copy
    for step, payload in numbers.items():
        if isinstance(payload, dict) and "figures" in payload:
            figures[step] = payload.pop("figures")
    return numbers, figures


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "site data.xlsx"
    res = run_full_analysis(p)
    nums, figs = split_numbers_and_figures(res)
    print(json.dumps(nums, indent=2))
    print("\nFIGURE KEYS:", {k: list(v.keys()) for k, v in figs.items()})
