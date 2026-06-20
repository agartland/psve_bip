"""Two-phase sampling weight estimation (IPS weights)."""

import warnings
from typing import List, Optional

import numpy as np
import pandas as pd

from psve_bip.trial_data import TrialData


class IPSSampling:
    """Estimate inverse probability of sampling (IPS) weights for two-phase design.

    Computes empirical per-stratum sampling probabilities in the vaccine arm:
        pi_hat(W_k) = n_sampled(W_k) / n_total(W_k)

    and returns weights 1/pi_hat for each vaccine arm participant.

    Parameters
    ----------
    strata_cols : list of str, optional
        Additional columns (beyond event indicator) for defining sampling
        strata. If None, stratification is by event indicator only.
    max_weight : float
        Warn if any weight exceeds this value (default 20).
    """

    def __init__(
        self,
        strata_cols: Optional[List[str]] = None,
        max_weight: float = 20.0,
    ):
        self.strata_cols = strata_cols
        self.max_weight = max_weight
        self.strata_probs_ = None
        self.weights_ = None

    def fit(self, data: TrialData) -> 'IPSSampling':
        """Compute per-stratum sampling probabilities in the vaccine arm.

        Parameters
        ----------
        data : TrialData
            Trial data object.

        Returns
        -------
        self
        """
        vax = data.vaccine_arm

        strata_key = [data.event_col]
        if self.strata_cols is not None:
            strata_key = strata_key + self.strata_cols

        strata_probs = {}
        weights = pd.Series(np.nan, index=vax.index)

        for stratum_val, group in vax.groupby(strata_key):
            n_total = len(group)
            n_sampled = group[data.phase2_col].sum()
            if n_total == 0:
                continue
            pi_hat = n_sampled / n_total
            if pi_hat == 0:
                warnings.warn(
                    f"Stratum {stratum_val} has no phase-2 sampled participants. "
                    f"IPS weight is undefined for this stratum.",
                    stacklevel=2,
                )
                continue
            strata_probs[stratum_val] = pi_hat
            weights.loc[group.index] = 1.0 / pi_hat

        if (weights > self.max_weight).any():
            max_w = weights.max()
            warnings.warn(
                f"Extreme IPS weight detected: {max_w:.1f} "
                f"(threshold: {self.max_weight}). "
                f"This indicates severe sampling imbalance.",
                stacklevel=2,
            )

        self.strata_probs_ = strata_probs
        self.weights_ = weights
        return self

    def get_weights(self) -> pd.Series:
        """Return IPS weights (1/pi_hat) for each vaccine arm participant."""
        if self.weights_ is None:
            raise RuntimeError("Must call fit() before get_weights()")
        return self.weights_
