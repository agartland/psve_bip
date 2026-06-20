"""Linear BIP imputation model for predicting S from (X, BIP)."""

import copy
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import r2_score


class LinearBIPModel:
    """Parametric BIP imputation model: linear or ridge regression
    of post-vaccination marker on BIP and baseline covariates.

    Parameters
    ----------
    method : str
        'ols' for ordinary least squares, 'ridge' for L2-regularized.
    alpha : float or 'auto'
        Regularization strength for ridge. 'auto' selects via LOO-CV
        from [0.01, 0.1, 1.0, 10.0].
    log_transform_marker : bool
        If True, fit model to log(S + eps), predict exp(y_hat) - eps.
    """

    _EPS = 1e-6

    def __init__(
        self,
        method: str = 'ridge',
        alpha: Union[float, str] = 'auto',
        log_transform_marker: bool = True,
    ):
        if method not in ('ols', 'ridge'):
            raise ValueError(f"method must be 'ols' or 'ridge', got {method!r}")
        self.method = method
        self.alpha = alpha
        self.log_transform_marker = log_transform_marker
        self.model_ = None
        self.r2_ = None
        self.feature_names_ = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> 'LinearBIPModel':
        """Fit regression model.

        Parameters
        ----------
        X : pd.DataFrame
            Features (BIP columns + covariate columns).
        y : array-like
            Observed marker values S.
        weights : array-like, optional
            IPS sample weights for weighted fitting.

        Returns
        -------
        self
        """
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else None

        if self.log_transform_marker:
            y_fit = np.log(y_arr + self._EPS)
        else:
            y_fit = y_arr

        if self.method == 'ols':
            self.model_ = LinearRegression()
        elif self.method == 'ridge':
            if self.alpha == 'auto':
                self.model_ = RidgeCV(
                    alphas=[0.01, 0.1, 1.0, 10.0],
                    scoring='r2',
                )
            else:
                self.model_ = Ridge(alpha=float(self.alpha))

        fit_kwargs = {}
        if weights is not None:
            fit_kwargs['sample_weight'] = np.asarray(weights, dtype=float)

        self.model_.fit(X_arr, y_fit, **fit_kwargs)

        y_pred_fit = self.model_.predict(X_arr)
        sw = fit_kwargs.get('sample_weight')
        if self.log_transform_marker:
            self.r2_ = r2_score(y_fit, y_pred_fit, sample_weight=sw)
        else:
            self.r2_ = r2_score(y_arr, y_pred_fit, sample_weight=sw)

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predicted S values.

        Parameters
        ----------
        X : pd.DataFrame or array-like
            Features for prediction.

        Returns
        -------
        array of predicted marker values
        """
        if self.model_ is None:
            raise RuntimeError("Must call fit() before predict()")
        X_arr = np.asarray(X, dtype=float)
        y_pred = self.model_.predict(X_arr)
        if self.log_transform_marker:
            return np.exp(y_pred) - self._EPS
        return y_pred

    def clone(self) -> 'LinearBIPModel':
        """Return unfitted copy with same hyperparameters."""
        return LinearBIPModel(
            method=self.method,
            alpha=self.alpha,
            log_transform_marker=self.log_transform_marker,
        )
