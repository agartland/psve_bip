import pytest
import numpy as np
import pandas as pd

from psve_bip.trial_data import TrialData
from psve_bip.bootstrap import StratifiedBootstrap, _run_psve_pipeline


def _make_trial_data(n_vax=200, n_pbo=200, beta_s=-1.0, seed=42):
    rng = np.random.default_rng(seed)
    n = n_vax + n_pbo
    arm = np.array([1] * n_vax + [0] * n_pbo)

    bip = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)

    # S(0) from placebo-arm-like distribution
    s0 = rng.beta(2, 5, n) * 0.5
    # S(1) = S(0) + vaccine boost + BIP contribution
    s1 = s0 + 0.3 + 0.2 * bip + rng.normal(0, 0.1, n)
    s1 = np.clip(s1, 0.01, 1.0)

    s_obs = np.where(arm == 1, s1, s0)

    lp = beta_s * np.where(arm == 1, s1, 0) + 0.3 * x1
    scale = np.exp(-lp)
    time = rng.weibull(1.0, n) * scale * 300
    censor = rng.exponential(500, n)
    obs_time = np.minimum(time, censor).clip(min=60)
    event = (time <= censor).astype(int)

    # Two-phase sampling in vaccine arm
    phase2 = np.ones(n, dtype=int)
    vax_noncase = (arm == 1) & (event == 0)
    phase2[vax_noncase & (rng.random(n) > 0.5)] = 0

    s_with_missing = s_obs.copy()
    s_with_missing[(arm == 1) & (phase2 == 0)] = np.nan

    df = pd.DataFrame({
        'arm': arm, 'time': obs_time, 'event': event, 'S': s_with_missing,
        'phase2': phase2, 'BIP': bip, 'X1': x1,
    })

    return TrialData(
        df=df, arm_col='arm', time_col='time', event_col='event',
        marker_col='S', phase2_col='phase2', bip_col='BIP',
        covariate_cols=['X1'], t0=365.0, tau=57.0,
    )


def _make_config(data):
    phase2 = data.phase2_sample
    marker_vals = phase2['S'].dropna().values
    s_grid = np.quantile(marker_vals, np.linspace(0.1, 0.9, 10))
    return {
        's_grid': s_grid,
        'marker_col': 'S',
        'time_col': 'time',
        'event_col': 'event',
        'covariate_cols': ['X1'],
        'bip_cols': ['BIP'],
        't0': 365.0,
        'penalizer': 0.01,
        'bip_method': 'ridge',
        'bip_alpha': 'auto',
        'log_transform_marker': True,
    }


class TestStratifiedBootstrap:
    def test_resampling_preserves_stratum_sizes(self):
        data = _make_trial_data()
        bs = StratifiedBootstrap(B=1)
        rng = np.random.default_rng(42)

        boot_df = bs._stratified_resample(data, rng)

        orig_vax = data.vaccine_arm
        orig_pbo = data.placebo_arm

        boot_vax = boot_df[boot_df['arm'] == 1]
        boot_pbo = boot_df[boot_df['arm'] == 0]

        assert len(boot_vax) == len(orig_vax)
        assert len(boot_pbo) == len(orig_pbo)

    def test_pipeline_runs(self):
        data = _make_trial_data()
        config = _make_config(data)
        psve = _run_psve_pipeline(config, data)
        assert psve.shape == config['s_grid'].shape
        # Should have some non-NaN values
        assert np.isfinite(psve).sum() > 0

    def test_bootstrap_se_positive(self):
        data = _make_trial_data()
        config = _make_config(data)
        bs = StratifiedBootstrap(B=20, n_jobs=1, seed=42)
        bs.fit(config, data)

        se = bs.se()
        assert (se >= 0).all()
        assert (se > 0).any()

    def test_ci_contains_estimate(self):
        data = _make_trial_data()
        config = _make_config(data)
        psve_point = _run_psve_pipeline(config, data)

        bs = StratifiedBootstrap(B=50, n_jobs=1, seed=42)
        bs.fit(config, data)
        lower, upper = bs.ci()

        # Point estimate should be within bootstrap CI for most grid points
        in_ci = (lower <= psve_point) & (psve_point <= upper)
        assert in_ci.sum() >= len(psve_point) * 0.5

    def test_n_successful_plus_failed_equals_B(self):
        data = _make_trial_data()
        config = _make_config(data)
        bs = StratifiedBootstrap(B=10, n_jobs=1, seed=42)
        bs.fit(config, data)
        assert bs.n_successful_ + bs.n_failed_ == 10

    def test_bca_raises(self):
        with pytest.raises(NotImplementedError, match="Stage 2"):
            StratifiedBootstrap(ci_method='bca')

    def test_before_fit_raises(self):
        bs = StratifiedBootstrap()
        with pytest.raises(RuntimeError):
            bs.se()
        with pytest.raises(RuntimeError):
            bs.ci()
