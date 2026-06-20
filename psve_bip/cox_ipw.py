"""IPS-weighted Cox proportional hazards model with flexible marker specification."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from psve_bip.breslow import BreslowEstimator


class IPWCoxModel:
    """IPS-weighted Cox PH model with flexible marker specification.

    In Stage 1, only marker_transform='linear' is supported.

    Parameters
    ----------
    marker_col : str
        Column containing marker values in the fitting data.
    covariate_cols : list of str
        Baseline covariates to include.
    marker_transform : str
        How to enter marker into linear predictor.
        'linear' (Stage 1) or 'ns' (Stage 3, not yet implemented).
    spline_df : int, optional
        Degrees of freedom for natural cubic spline (Stage 3).
    spline_boundary_quantiles : tuple
        Quantiles for boundary knots (Stage 3).
    t0 : float
        Study endpoint time.
    penalizer : float
        L2 penalizer for Cox model fitting (default 0.01).
    """

    def __init__(
        self,
        marker_col: str,
        covariate_cols: List[str],
        marker_transform: str = 'linear',
        spline_df: Optional[int] = None,
        spline_boundary_quantiles: Tuple[float, float] = (0.05, 0.95),
        t0: float = 365.0,
        penalizer: float = 0.01,
    ):
        if marker_transform != 'linear':
            raise NotImplementedError(
                f"marker_transform='{marker_transform}' is planned for "
                f"Stage 3 (spline Cox models). Use marker_transform='linear'."
            )
        self.marker_col = marker_col
        self.covariate_cols = list(covariate_cols)
        self.marker_transform = marker_transform
        self.spline_df = spline_df
        self.spline_boundary_quantiles = spline_boundary_quantiles
        self.t0 = t0
        self.penalizer = penalizer

        self.beta_ = None
        self.breslow_ = None
        self.cph_ = None
        self.feature_names_ = None
        self._time_col = None
        self._event_col = None

    def fit(
        self,
        df: pd.DataFrame,
        time_col: str,
        event_col: str,
        weights: Optional[np.ndarray] = None,
    ) -> 'IPWCoxModel':
        """Fit Cox model using lifelines with optional IPS weights.

        Parameters
        ----------
        df : pd.DataFrame
            Data with marker, covariates, time, and event columns.
        time_col : str
            Follow-up time column.
        event_col : str
            Event indicator column.
        weights : array-like, optional
            IPS weights for weighted partial likelihood.

        Returns
        -------
        self
        """
        self._time_col = time_col
        self._event_col = event_col
        self.feature_names_ = [self.marker_col] + self.covariate_cols

        fit_df = df[self.feature_names_ + [time_col, event_col]].copy()
        fit_df = fit_df.dropna(subset=[self.marker_col])

        if weights is not None:
            w = np.asarray(weights, dtype=float)
            if len(w) == len(df):
                # Align weights to the original df index, then subset
                weight_series = pd.Series(w, index=df.index)
                fit_df['__weight__'] = weight_series.loc[fit_df.index].values
            else:
                fit_df['__weight__'] = w[:len(fit_df)]

        self.cph_ = CoxPHFitter(penalizer=self.penalizer)

        if weights is not None:
            self.cph_.fit(
                fit_df,
                duration_col=time_col,
                event_col=event_col,
                weights_col='__weight__',
                robust=True,
            )
        else:
            self.cph_.fit(
                fit_df,
                duration_col=time_col,
                event_col=event_col,
            )

        self.beta_ = {
            name: float(self.cph_.params_[name])
            for name in self.feature_names_
        }

        # Compute custom Breslow estimator from fitted model
        lp = np.zeros(len(fit_df))
        for name in self.feature_names_:
            lp += self.beta_[name] * fit_df[name].values

        w_breslow = None
        if weights is not None:
            w_breslow = fit_df['__weight__'].values

        self.breslow_ = BreslowEstimator().fit(
            event_times=fit_df[time_col].values,
            event_indicators=fit_df[event_col].values,
            linear_predictors=lp,
            weights=w_breslow,
        )

        return self

    def _compute_linear_predictor(
        self, df: pd.DataFrame, marker_value: float
    ) -> np.ndarray:
        """Compute V^T beta with marker set to marker_value."""
        lp = np.full(len(df), self.beta_[self.marker_col] * marker_value)
        for col in self.covariate_cols:
            lp += self.beta_[col] * df[col].values
        return lp

    def predict_survival(
        self,
        df: pd.DataFrame,
        marker_value: float,
        t: Optional[float] = None,
    ) -> np.ndarray:
        """Compute S(t | S=marker_value, X_i) for each row in df.

        Parameters
        ----------
        df : pd.DataFrame
            Participant data (covariates must be present).
        marker_value : float
            Value to set the marker column to.
        t : float, optional
            Time point (default: self.t0).

        Returns
        -------
        array of shape (n,)
            Survival probabilities.
        """
        if self.breslow_ is None:
            raise RuntimeError("Must call fit() before predict_survival()")
        if t is None:
            t = self.t0
        lp = self._compute_linear_predictor(df, marker_value)
        return self.breslow_.survival_function_vectorized(t, lp)

    def predict_risk(
        self,
        df: pd.DataFrame,
        marker_value: float,
    ) -> np.ndarray:
        """Compute 1 - S(t0 | S=marker_value, X_i) for each row.

        Parameters
        ----------
        df : pd.DataFrame
            Participant data.
        marker_value : float
            Value to set the marker column to.

        Returns
        -------
        array of shape (n,)
            Risk values (probability of event by t0).
        """
        return 1.0 - self.predict_survival(df, marker_value)
