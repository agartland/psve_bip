import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from psve_bip.trial_data import TrialData
from psve_bip.viz import plot_psve_curve, plot_bip_vs_marker, plot_bip_placebo_diagnostic


def _make_trial_data(seed=42):
    rng = np.random.default_rng(seed)
    n = 400
    arm = np.array([1] * 200 + [0] * 200)
    bip = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)
    s0 = rng.beta(2, 5, n) * 0.5
    s1 = s0 + 0.3 + 0.2 * bip + rng.normal(0, 0.1, n)
    s1 = np.clip(s1, 0.01, 1.0)
    s_obs = np.where(arm == 1, s1, s0)
    time = rng.exponential(300, n).clip(min=60)
    event = rng.binomial(1, 0.1, n)
    phase2 = np.ones(n, dtype=int)
    vax_noncase = (arm == 1) & (event == 0)
    phase2[vax_noncase & (rng.random(n) > 0.5)] = 0
    s_with_missing = s_obs.copy()
    s_with_missing[(arm == 1) & (phase2 == 0)] = np.nan

    df = pd.DataFrame({
        'arm': arm, 'time': time, 'event': event, 'S': s_with_missing,
        'phase2': phase2, 'BIP': bip, 'X1': x1,
    })
    return TrialData(
        df=df, arm_col='arm', time_col='time', event_col='event',
        marker_col='S', phase2_col='phase2', bip_col='BIP',
        covariate_cols=['X1'], t0=365.0, tau=57.0,
    )


def _make_result_df():
    s1 = np.linspace(0.1, 0.9, 20)
    return pd.DataFrame({
        's1': s1,
        'psve_est': np.linspace(0.1, 0.6, 20),
        'se': np.full(20, 0.05),
        'ci_lower': np.linspace(0.0, 0.5, 20),
        'ci_upper': np.linspace(0.2, 0.7, 20),
        'r_vax': np.linspace(0.08, 0.03, 20),
        'r_pbo': np.full(20, 0.1),
    })


class TestPlotPSVECurve:
    def test_runs_without_error(self):
        result = _make_result_df()
        fig = plot_psve_curve(result, result['s1'].values)
        assert fig is not None

    def test_with_density(self):
        result = _make_result_df()
        marker_vals = np.random.default_rng(42).normal(0.5, 0.2, 100)
        fig = plot_psve_curve(
            result, result['s1'].values, marker_values=marker_vals,
        )
        assert fig is not None

    def test_without_ci(self):
        result = _make_result_df()
        fig = plot_psve_curve(result, result['s1'].values, include_ci=False)
        assert fig is not None


class TestBIPDiagnostics:
    def test_bip_vs_marker_runs(self):
        data = _make_trial_data()
        fig = plot_bip_vs_marker(data)
        assert fig is not None

    def test_placebo_diagnostic_runs(self):
        data = _make_trial_data()
        fig, results = plot_bip_placebo_diagnostic(data)
        assert fig is not None
        assert 'hr' in results
        assert 'p_value' in results
        assert 'ci_lower' in results
        assert 'ci_upper' in results
        assert results['hr'] > 0
