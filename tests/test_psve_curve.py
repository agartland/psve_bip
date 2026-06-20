import pytest
import numpy as np
import pandas as pd

from psve_bip.trial_data import TrialData
from psve_bip.psve_curve import PSVECurve


def _make_trial_data(n_vax=200, n_pbo=200, beta_s=-1.0, seed=42):
    rng = np.random.default_rng(seed)
    n = n_vax + n_pbo
    arm = np.array([1] * n_vax + [0] * n_pbo)

    bip = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)

    s0 = rng.beta(2, 5, n) * 0.5
    s1 = s0 + 0.3 + 0.2 * bip + rng.normal(0, 0.1, n)
    s1 = np.clip(s1, 0.01, 1.0)

    s_obs = np.where(arm == 1, s1, s0)

    lp = beta_s * np.where(arm == 1, s1, 0) + 0.3 * x1
    scale = np.exp(-lp)
    time = rng.weibull(1.0, n) * scale * 300
    censor = rng.exponential(500, n)
    obs_time = np.minimum(time, censor).clip(min=60)
    event = (time <= censor).astype(int)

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


class TestPSVECurveConstruction:
    def test_valid_construction(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10)
        assert model.estimation_mode == 'simple'
        assert model.variance_method == 'bootstrap'

    def test_full_mode_raises(self):
        td = _make_trial_data()
        with pytest.raises(NotImplementedError, match="Stage 4"):
            PSVECurve(data=td, estimation_mode='full')

    def test_analytic_variance_raises(self):
        td = _make_trial_data()
        with pytest.raises(NotImplementedError, match="Stage 5"):
            PSVECurve(data=td, variance_method='analytic')

    def test_tmle_raises(self):
        td = _make_trial_data()
        with pytest.raises(NotImplementedError, match="Stage 6"):
            PSVECurve(data=td, tmle=True)

    def test_auto_s_grid(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10)
        assert len(model.s_grid) == 50

    def test_custom_s_grid(self):
        td = _make_trial_data()
        grid = np.linspace(0.1, 0.8, 20)
        model = PSVECurve(data=td, s_grid=grid, n_bootstrap=10)
        assert len(model.s_grid) == 20


class TestPSVECurveFit:
    def test_fit_runs_to_completion(self):
        td = _make_trial_data()
        model = PSVECurve(
            data=td, n_bootstrap=20, n_jobs=1, seed=42,
        )
        model.fit()

        assert model.psve_est_ is not None
        assert model.se_bootstrap_ is not None
        assert model.ci_lower_ is not None
        assert model.ci_upper_ is not None
        assert len(model.psve_est_) == len(model.s_grid)

    def test_bip_r2_populated(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10, n_jobs=1)
        model.fit()
        assert model.bip_r2_vax_ is not None
        assert model.bip_r2_pbo_ is not None

    def test_summary_dataframe(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10, n_jobs=1)
        model.fit()
        df = model.summary()

        assert isinstance(df, pd.DataFrame)
        expected_cols = {'s1', 'psve_est', 'se', 'ci_lower', 'ci_upper',
                         'r_vax', 'r_pbo'}
        assert expected_cols == set(df.columns)
        assert len(df) == len(model.s_grid)

    def test_summary_before_fit_raises(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10)
        with pytest.raises(RuntimeError):
            model.summary()

    def test_sensitivity_raises(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10, n_jobs=1)
        model.fit()
        with pytest.raises(NotImplementedError, match="Stage 2"):
            model.sensitivity_analysis()

    def test_null_psve_near_zero(self):
        """Under null (beta_s=0), PSVE should be near zero."""
        td = _make_trial_data(beta_s=0.0, n_vax=300, n_pbo=300, seed=99)
        model = PSVECurve(
            data=td, n_bootstrap=10, n_jobs=1, seed=42,
        )
        model.fit()
        # Point estimates should be relatively close to zero
        assert np.abs(model.psve_est_).mean() < 0.3

    def test_repr(self):
        td = _make_trial_data()
        model = PSVECurve(data=td, n_bootstrap=10)
        r = repr(model)
        assert "PSVECurve" in r
        assert "fitted=False" in r

        model.fit()
        r2 = repr(model)
        assert "fitted=True" in r2
