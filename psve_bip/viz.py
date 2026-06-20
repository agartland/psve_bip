"""Visualization for PSVE curves and BIP diagnostics."""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.figure


def plot_psve_curve(
    result: pd.DataFrame,
    s_grid: np.ndarray,
    marker_values: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    include_ci: bool = True,
    include_density: bool = True,
    title: str = "PSVE Curve",
    xlabel: str = "Post-Vaccination Marker S(1)",
    ylabel: str = "Vaccine Efficacy (%)",
    ci_color: str = "steelblue",
    ci_alpha: float = 0.2,
    line_color: str = "steelblue",
) -> matplotlib.figure.Figure:
    """Plot PSVE(s1) curve with confidence interval ribbon.

    Parameters
    ----------
    result : pd.DataFrame
        From PSVECurve.summary(). Must have columns: s1, psve_est,
        ci_lower, ci_upper.
    s_grid : array
        Marker grid values.
    marker_values : array, optional
        Observed marker values for density rug.
    ax : matplotlib Axes, optional
        Axes to plot on. If None, creates new figure.
    include_ci : bool
        Include CI ribbon.
    include_density : bool
        Include marker density rug/histogram.
    title, xlabel, ylabel : str
        Plot labels.
    ci_color : str
        Color for CI ribbon.
    ci_alpha : float
        Transparency for CI ribbon.
    line_color : str
        Color for PSVE curve line.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if include_density and marker_values is not None:
        fig, (ax_main, ax_dens) = plt.subplots(
            2, 1, figsize=(8, 6), height_ratios=[4, 1],
            sharex=True, gridspec_kw={'hspace': 0.05},
        )
    else:
        if ax is None:
            fig, ax_main = plt.subplots(figsize=(8, 5))
        else:
            ax_main = ax
            fig = ax.get_figure()
        ax_dens = None

    # Main PSVE curve
    psve_pct = result['psve_est'].values * 100
    ax_main.plot(result['s1'], psve_pct, color=line_color, linewidth=2)

    if include_ci and 'ci_lower' in result.columns:
        ax_main.fill_between(
            result['s1'],
            result['ci_lower'].values * 100,
            result['ci_upper'].values * 100,
            color=ci_color, alpha=ci_alpha,
        )

    ax_main.axhline(y=0, color='grey', linestyle='--', linewidth=0.8)
    ax_main.set_ylabel(ylabel)
    ax_main.set_title(title)

    if ax_dens is None:
        ax_main.set_xlabel(xlabel)

    # Density panel
    if ax_dens is not None and marker_values is not None:
        ax_dens.hist(
            marker_values, bins=30, density=True,
            color='grey', alpha=0.5, edgecolor='white',
        )
        ax_dens.set_xlabel(xlabel)
        ax_dens.set_ylabel("Density")
        ax_dens.set_yticks([])

    return fig


def plot_bip_vs_marker(
    data,
    ax: Optional[plt.Axes] = None,
) -> matplotlib.figure.Figure:
    """Scatter plot of BIP vs observed S in vaccine arm phase-2.

    Parameters
    ----------
    data : TrialData
        Trial data object.
    ax : matplotlib Axes, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.get_figure()

    phase2 = data.phase2_sample
    s_vals = phase2[data.marker_col].dropna()

    for bip_col in data.bip_cols:
        bip_vals = phase2.loc[s_vals.index, bip_col]
        corr = np.corrcoef(bip_vals, s_vals)[0, 1]
        ax.scatter(bip_vals, s_vals, alpha=0.4, s=10, label=f"{bip_col}")
        ax.set_xlabel(f"BIP ({bip_col})")

    ax.set_ylabel(f"Marker ({data.marker_col})")
    ax.set_title(f"BIP vs Marker (R={corr:.2f})")

    return fig


def plot_bip_placebo_diagnostic(
    data,
    ax: Optional[plt.Axes] = None,
) -> Tuple[matplotlib.figure.Figure, dict]:
    """KM curves by BIP quartile in placebo arm.

    Tests whether BIP independently predicts outcome in placebo arm
    (diagnostic for U proxy vs treatment predictor).

    Parameters
    ----------
    data : TrialData
        Trial data object.
    ax : matplotlib Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    results : dict
        Keys: 'hr', 'p_value', 'ci_lower', 'ci_upper' from
        Cox regression of T ~ BIP in placebo arm.
    """
    from lifelines import CoxPHFitter, KaplanMeierFitter

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    pbo = data.placebo_arm
    bip_col = data.bip_cols[0]

    # Cox regression for BIP-T association in placebo arm
    cox_df = pbo[[bip_col, data.time_col, data.event_col] + data.covariate_cols].copy()
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(cox_df, duration_col=data.time_col, event_col=data.event_col)

    hr = float(np.exp(cph.params_[bip_col]))
    ci = cph.confidence_intervals_.loc[bip_col]
    p_val = float(cph.summary.loc[bip_col, 'p'])

    results = {
        'hr': hr,
        'p_value': p_val,
        'ci_lower': float(np.exp(ci.iloc[0])),
        'ci_upper': float(np.exp(ci.iloc[1])),
    }

    # KM curves by BIP quartile
    quartiles = pd.qcut(pbo[bip_col], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    kmf = KaplanMeierFitter()

    for label in ['Q1', 'Q2', 'Q3', 'Q4']:
        mask = quartiles == label
        subset = pbo[mask]
        kmf.fit(
            subset[data.time_col], subset[data.event_col],
            label=f"BIP {label}",
        )
        kmf.plot_survival_function(ax=ax)

    ax.set_title(
        f"Placebo Arm: KM by BIP Quartile\n"
        f"HR={hr:.2f} (95% CI: {results['ci_lower']:.2f}-{results['ci_upper']:.2f}), "
        f"p={p_val:.3f}"
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Survival Probability")

    return fig, results
