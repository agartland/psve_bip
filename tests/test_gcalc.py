import pytest
import numpy as np
import pandas as pd

from psve_bip.cox_ipw import IPWCoxModel
from psve_bip.gcalc import GComputation


def _fit_model(beta_s=-1.0, n=500, seed=42):
    rng = np.random.default_rng(seed)
    s = rng.normal(0.5, 0.3, n)
    x1 = rng.normal(0, 1, n)

    lp = beta_s * s + 0.3 * x1
    scale = np.exp(-lp)
    time = rng.weibull(1.0, n) * scale * 200
    censor_time = rng.exponential(500, n)
    observed_time = np.minimum(time, censor_time).clip(min=60)
    event = (time <= censor_time).astype(int)

    df = pd.DataFrame({
        'S': s, 'X1': x1, 'time': observed_time, 'event': event,
    })
    model = IPWCoxModel(marker_col='S', covariate_cols=['X1'], t0=365.0)
    model.fit(df, time_col='time', event_col='event')
    return model, df


class TestGComputation:
    def test_risk_in_01(self):
        model, df = _fit_model()
        gc = GComputation(model)
        s_grid = np.linspace(0.1, 0.9, 20)
        risks = gc.marginalized_risk(df, s_grid)
        assert (risks >= 0).all()
        assert (risks <= 1).all()

    def test_risk_decreases_with_marker_for_negative_beta(self):
        model, df = _fit_model(beta_s=-2.0, n=1000)
        gc = GComputation(model)
        s_grid = np.linspace(0.1, 0.9, 20)
        risks = gc.marginalized_risk(df, s_grid)
        # Risk should generally decrease as marker increases
        assert risks[0] > risks[-1]

    def test_constant_risk_under_null(self):
        model, df = _fit_model(beta_s=0.0, n=1000)
        gc = GComputation(model)
        s_grid = np.linspace(0.1, 0.9, 20)
        risks = gc.marginalized_risk(df, s_grid)
        # Under null, risk should be approximately constant
        assert np.std(risks) < 0.02

    def test_output_shape(self):
        model, df = _fit_model()
        gc = GComputation(model)
        s_grid = np.linspace(0.1, 0.9, 50)
        risks = gc.marginalized_risk(df, s_grid)
        assert risks.shape == (50,)

    def test_unfitted_model_raises(self):
        model = IPWCoxModel(marker_col='S', covariate_cols=['X1'], t0=365.0)
        with pytest.raises(RuntimeError):
            GComputation(model)
