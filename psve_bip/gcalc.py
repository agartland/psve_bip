"""G-computation: marginalize conditional survival over covariate distribution."""

import numpy as np
import pandas as pd

from psve_bip.cox_ipw import IPWCoxModel


class GComputation:
    """G-computation estimator for marginalized risk.

    For each marker value s1 in a grid, compute the marginalized risk:

        r_M(s1) = (1/n) * sum_i [1 - S(t0 | S=s1, X_i)]

    where the average is over all participants in the provided data.

    Parameters
    ----------
    cox_model : IPWCoxModel
        Fitted Cox model for one arm.
    """

    def __init__(self, cox_model: IPWCoxModel):
        if cox_model.breslow_ is None:
            raise RuntimeError("cox_model must be fitted before GComputation")
        self.cox_model = cox_model

    def marginalized_risk(
        self,
        df: pd.DataFrame,
        s_grid: np.ndarray,
    ) -> np.ndarray:
        """Compute marginalized risk at each marker value in s_grid.

        Parameters
        ----------
        df : pd.DataFrame
            Participant data (must contain covariate columns used by cox_model).
        s_grid : array-like
            Array of marker values at which to evaluate risk.

        Returns
        -------
        risks : array of shape (len(s_grid),)
            Marginalized risk at each marker level.
        """
        s_grid = np.asarray(s_grid, dtype=float)
        risks = np.zeros(len(s_grid))
        for k, s1 in enumerate(s_grid):
            risks[k] = self.cox_model.predict_risk(df, marker_value=s1).mean()
        return risks
