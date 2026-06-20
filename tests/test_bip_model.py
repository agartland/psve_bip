import pytest
import numpy as np
import pandas as pd

from psve_bip.bip_model import LinearBIPModel


def _make_bip_data(n=300, seed=42):
    rng = np.random.default_rng(seed)
    bip = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    # True relationship: S = 0.5 + 0.3*BIP + 0.2*X1 + noise
    s = 0.5 + 0.3 * bip + 0.2 * x1 + rng.normal(0, 0.3, n)
    s = np.clip(s, 0.01, 2.0)
    X = pd.DataFrame({'BIP': bip, 'X1': x1, 'X2': x2})
    return X, s


class TestLinearBIPModel:
    def test_ols_fit_predict(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ols', log_transform_marker=False)
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape == y.shape
        assert model.r2_ > 0.3

    def test_ridge_auto_alpha(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ridge', alpha='auto')
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape == y.shape
        assert model.r2_ > 0.3

    def test_ridge_fixed_alpha(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ridge', alpha=1.0)
        model.fit(X, y)
        assert model.r2_ > 0.0

    def test_ridge_shrinks_coefficients(self):
        X, y = _make_bip_data()
        ols = LinearBIPModel(method='ols', log_transform_marker=False)
        ols.fit(X, y)
        ridge = LinearBIPModel(method='ridge', alpha=10.0, log_transform_marker=False)
        ridge.fit(X, y)

        ols_coef_norm = np.linalg.norm(ols.model_.coef_)
        ridge_coef_norm = np.linalg.norm(ridge.model_.coef_)
        assert ridge_coef_norm < ols_coef_norm

    def test_r2_in_range(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ols', log_transform_marker=False)
        model.fit(X, y)
        assert 0.0 < model.r2_ <= 1.0

    def test_weighted_fit_differs(self):
        X, y = _make_bip_data()
        rng = np.random.default_rng(99)
        weights = rng.uniform(0.5, 3.0, len(y))

        m_unweighted = LinearBIPModel(method='ols', log_transform_marker=False)
        m_unweighted.fit(X, y)

        m_weighted = LinearBIPModel(method='ols', log_transform_marker=False)
        m_weighted.fit(X, y, weights=weights)

        assert not np.allclose(m_unweighted.model_.coef_, m_weighted.model_.coef_)

    def test_log_transform_positive_predictions(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ridge', log_transform_marker=True)
        model.fit(X, y)
        pred = model.predict(X)
        # With log transform, predictions should be > -eps (effectively positive)
        assert (pred > -1e-5).all()

    def test_clone_returns_unfitted(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ridge', alpha=1.0, log_transform_marker=True)
        model.fit(X, y)

        cloned = model.clone()
        assert cloned.model_ is None
        assert cloned.r2_ is None
        assert cloned.method == model.method
        assert cloned.alpha == model.alpha
        assert cloned.log_transform_marker == model.log_transform_marker

    def test_predict_before_fit_raises(self):
        X, _ = _make_bip_data()
        model = LinearBIPModel()
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            LinearBIPModel(method='lasso')

    def test_feature_names_stored(self):
        X, y = _make_bip_data()
        model = LinearBIPModel(method='ols', log_transform_marker=False)
        model.fit(X, y)
        assert model.feature_names_ == ['BIP', 'X1', 'X2']
