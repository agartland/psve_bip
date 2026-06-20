"""IPS-weighted Breslow estimator for baseline cumulative hazard."""

from typing import Optional

import numpy as np


class BreslowEstimator:
    """IPS-weighted Breslow estimator for baseline cumulative hazard.

    Implements the weighted Breslow estimator from Kenny et al. (2025) Eq. 3:

        Lambda_hat(t) = sum_{t_j <= t} [ d_j / S_n(t_j, beta) ]

    where S_n(t, beta) = sum_{i in R(t)} w_i * exp(V_i^T beta)
    and d_j is the weighted number of events at time t_j.
    """

    def __init__(self):
        self.unique_times_ = None
        self.cumulative_hazard_ = None
        self.hazard_increments_ = None

    def fit(
        self,
        event_times: np.ndarray,
        event_indicators: np.ndarray,
        linear_predictors: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> 'BreslowEstimator':
        """Compute cumulative baseline hazard at each unique event time.

        Parameters
        ----------
        event_times : array of shape (n,)
            Observed follow-up times.
        event_indicators : array of shape (n,)
            Event indicators (1=event, 0=censored).
        linear_predictors : array of shape (n,)
            V^T beta for each observation.
        weights : array of shape (n,), optional
            IPS weights. Default: all ones.

        Returns
        -------
        self
        """
        event_times = np.asarray(event_times, dtype=float)
        event_indicators = np.asarray(event_indicators, dtype=float)
        linear_predictors = np.asarray(linear_predictors, dtype=float)
        n = len(event_times)

        if weights is None:
            weights = np.ones(n)
        else:
            weights = np.asarray(weights, dtype=float)

        exp_lp = np.exp(linear_predictors)

        order = np.argsort(event_times)
        sorted_times = event_times[order]
        sorted_events = event_indicators[order]
        sorted_exp_lp = exp_lp[order]
        sorted_weights = weights[order]

        weighted_exp_lp = sorted_weights * sorted_exp_lp

        # Risk set sum: sum of w_i * exp(lp_i) for i in R(t)
        # R(t) = {i : T_i >= t}
        # Use reverse cumsum for efficient computation
        risk_set_sum = np.cumsum(weighted_exp_lp[::-1])[::-1]

        # Find unique event times and aggregate
        event_mask = sorted_events == 1
        event_times_only = sorted_times[event_mask]

        if len(event_times_only) == 0:
            self.unique_times_ = np.array([])
            self.cumulative_hazard_ = np.array([])
            self.hazard_increments_ = np.array([])
            return self

        unique_event_times = np.unique(event_times_only)

        hazard_increments = np.zeros(len(unique_event_times))
        for k, t_k in enumerate(unique_event_times):
            # Weighted events at time t_k
            at_time = sorted_times == t_k
            d_k = (sorted_weights[at_time] * sorted_events[at_time]).sum()

            # Risk set sum at time t_k (first index where sorted_times >= t_k)
            idx = np.searchsorted(sorted_times, t_k, side='left')
            s_n = risk_set_sum[idx]

            if s_n > 0:
                hazard_increments[k] = d_k / s_n

        self.unique_times_ = unique_event_times
        self.hazard_increments_ = hazard_increments
        self.cumulative_hazard_ = np.cumsum(hazard_increments)
        return self

    def cumulative_hazard_at(self, t: float) -> float:
        """Return Lambda_0(t) via step function interpolation."""
        if self.unique_times_ is None:
            raise RuntimeError("Must call fit() first")
        if len(self.unique_times_) == 0 or t < self.unique_times_[0]:
            return 0.0
        idx = np.searchsorted(self.unique_times_, t, side='right') - 1
        return float(self.cumulative_hazard_[idx])

    def survival_function(self, t: float, lp: float) -> float:
        """Compute S(t | lp) = exp(-exp(lp) * Lambda_0(t)).

        Parameters
        ----------
        t : float
            Time point.
        lp : float
            Linear predictor V^T beta for a specific observation.

        Returns
        -------
        float
            Survival probability.
        """
        lambda_0_t = self.cumulative_hazard_at(t)
        return float(np.exp(-np.exp(lp) * lambda_0_t))

    def survival_function_vectorized(self, t: float, lp: np.ndarray) -> np.ndarray:
        """Vectorized survival function for an array of linear predictors.

        Parameters
        ----------
        t : float
            Time point.
        lp : array of shape (n,)
            Linear predictors.

        Returns
        -------
        array of shape (n,)
            Survival probabilities.
        """
        lambda_0_t = self.cumulative_hazard_at(t)
        return np.exp(-np.exp(lp) * lambda_0_t)
