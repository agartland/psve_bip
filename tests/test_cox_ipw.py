import pytest
import numpy as np
import pandas as pd

from psve_bip.cox_ipw import IPWCoxModel


def _make_cox_data(n=500, beta_s=-1.0, seed=42):
    """Simulate data from a Cox model with known coefficients."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0.5, 0.3, n)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)

    lp = beta_s * s + 0.3 * x1 + (-0.2) * x2
    # Weibull event times
    scale = np.exp(-lp)
    time = rng.weibull(1.0, n) * scale * 200
    censor_time = rng.exponential(500, n)

    observed_time = np.minimum(time, censor_time).clip(min=60)
    event = (time <= censor_time).astype(int)

    return pd.DataFrame({
        'S': s, 'X1': x1, 'X2': x2,
        'time': observed_time, 'event': event,
    })


class TestIPWCoxModel:
    def test_fit_and_predict(self):
        df = _make_cox_data()
        model = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model.fit(df, time_col='time', event_col='event')

        assert model.beta_ is not None
        assert 'S' in model.beta_
        assert model.breslow_ is not None

    def test_negative_beta_detected(self):
        df = _make_cox_data(beta_s=-2.0, n=1000)
        model = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model.fit(df, time_col='time', event_col='event')
        # True beta_S is -2.0; estimate should be negative
        assert model.beta_['S'] < 0

    def test_survival_in_01(self):
        df = _make_cox_data()
        model = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model.fit(df, time_col='time', event_col='event')

        surv = model.predict_survival(df, marker_value=0.5)
        assert (surv >= 0).all()
        assert (surv <= 1).all()

    def test_risk_equals_one_minus_survival(self):
        df = _make_cox_data()
        model = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model.fit(df, time_col='time', event_col='event')

        surv = model.predict_survival(df, marker_value=0.5)
        risk = model.predict_risk(df, marker_value=0.5)
        np.testing.assert_allclose(risk, 1.0 - surv)

    def test_higher_marker_lower_risk_with_negative_beta(self):
        df = _make_cox_data(beta_s=-2.0, n=1000)
        model = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model.fit(df, time_col='time', event_col='event')

        risk_low = model.predict_risk(df, marker_value=0.1).mean()
        risk_high = model.predict_risk(df, marker_value=0.9).mean()
        assert risk_high < risk_low

    def test_weighted_fit(self):
        df = _make_cox_data()
        rng = np.random.default_rng(99)
        weights = rng.uniform(0.5, 3.0, len(df))

        model_u = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model_u.fit(df, time_col='time', event_col='event')

        model_w = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model_w.fit(df, time_col='time', event_col='event', weights=weights)

        # Weighted and unweighted should give different betas
        assert model_w.beta_['S'] != pytest.approx(model_u.beta_['S'], abs=0.01)

    def test_ns_transform_raises(self):
        with pytest.raises(NotImplementedError, match="Stage 3"):
            IPWCoxModel(
                marker_col='S', covariate_cols=['X1'],
                marker_transform='ns'
            )

    def test_predict_before_fit_raises(self):
        model = IPWCoxModel(marker_col='S', covariate_cols=['X1'], t0=365.0)
        df = pd.DataFrame({'S': [0.5], 'X1': [0.0]})
        with pytest.raises(RuntimeError):
            model.predict_survival(df, marker_value=0.5)

    def test_feature_names_stored(self):
        df = _make_cox_data()
        model = IPWCoxModel(
            marker_col='S', covariate_cols=['X1', 'X2'], t0=365.0
        )
        model.fit(df, time_col='time', event_col='event')
        assert model.feature_names_ == ['S', 'X1', 'X2']
