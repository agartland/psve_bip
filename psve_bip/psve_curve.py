"""PSVECurve: main estimator orchestrating the full PSVE pipeline."""

import warnings
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from psve_bip.trial_data import TrialData
from psve_bip.two_phase import IPSSampling
from psve_bip.bip_model import LinearBIPModel
from psve_bip.cox_ipw import IPWCoxModel
from psve_bip.gcalc import GComputation
from psve_bip.bootstrap import StratifiedBootstrap, WarningCollector, _run_psve_pipeline


class PSVECurve:
    """Principal Surrogate Vaccine Efficacy curve estimator.

    Estimates PSVE(s1) for non-naive populations with BIP-based
    counterfactual imputation.

    Parameters
    ----------
    data : TrialData
        Trial data object.
    s_grid : array-like, optional
        Grid of marker values. Default: 50 quantile-spaced values from
        5th-95th percentile of observed S in vaccine arm phase-2.
    estimation_mode : str
        'simple' (Stage 1) or 'full' (Stage 4, not yet implemented).
    variance_method : str
        'bootstrap' (Stage 1) or 'analytic' (Stage 5, not yet implemented).
    bip_regression_method : str
        'ols' or 'ridge' for LinearBIPModel.
    bip_regularization_alpha : float or 'auto'
        Regularization strength for ridge.
    log_transform_marker : bool
        Whether to log-transform marker in BIP model.
    n_bootstrap : int
        Number of bootstrap replicates.
    bootstrap_ci_method : str
        'percentile' (Stage 1) or 'bca' (Stage 2).
    alpha : float
        Significance level for CIs (default 0.05).
    seed : int
        Random seed.
    n_jobs : int
        Parallelization via joblib.
    penalizer : float
        L2 penalizer for Cox model fitting.
    outcome_spline_df : int, optional
        Spline degrees of freedom (Stage 3).
    tmle : bool
        TMLE targeting (Stage 6).
    """

    STAGE_MAP = {
        'estimation_mode_full': (4, "SuperLearner BIP + spline Cox + TMLE"),
        'variance_analytic': (5, "Influence function variance"),
        'tmle': (6, "TMLE doubly robust targeting"),
        'ci_bca': (2, "BCa bootstrap confidence intervals"),
        'uniform_bands': (2, "Uniform confidence bands"),
        'sensitivity': (2, "Sensitivity analysis"),
        'splines': (3, "Spline Cox models"),
    }

    def __init__(
        self,
        data: TrialData,
        s_grid: Optional[np.ndarray] = None,
        estimation_mode: str = 'simple',
        variance_method: str = 'bootstrap',
        bip_regression_method: str = 'ridge',
        bip_regularization_alpha: Union[float, str] = 'auto',
        log_transform_marker: bool = True,
        n_bootstrap: int = 500,
        bootstrap_ci_method: str = 'percentile',
        alpha: float = 0.05,
        seed: int = 42,
        n_jobs: int = -1,
        penalizer: float = 0.01,
        outcome_spline_df: Optional[int] = None,
        tmle: bool = False,
        bip_learners: Optional[list] = None,
        cv_folds: int = 5,
        n_mc_bands: int = 10000,
    ):
        if estimation_mode == 'full':
            self._check_stage('estimation_mode_full')
        if estimation_mode not in ('simple',):
            raise ValueError(
                f"estimation_mode must be 'simple', got {estimation_mode!r}"
            )
        if variance_method == 'analytic':
            self._check_stage('variance_analytic')
        if variance_method not in ('bootstrap',):
            raise ValueError(
                f"variance_method must be 'bootstrap', got {variance_method!r}"
            )
        if tmle:
            self._check_stage('tmle')
        if bootstrap_ci_method == 'bca':
            self._check_stage('ci_bca')
        if outcome_spline_df is not None and outcome_spline_df > 1:
            self._check_stage('splines')

        self.data = data
        self.estimation_mode = estimation_mode
        self.variance_method = variance_method
        self.bip_regression_method = bip_regression_method
        self.bip_regularization_alpha = bip_regularization_alpha
        self.log_transform_marker = log_transform_marker
        self.n_bootstrap = n_bootstrap
        self.bootstrap_ci_method = bootstrap_ci_method
        self.alpha = alpha
        self.seed = seed
        self.n_jobs = n_jobs
        self.penalizer = penalizer

        # Compute s_grid
        if s_grid is not None:
            self.s_grid = np.asarray(s_grid, dtype=float)
        else:
            marker_vals = data.phase2_sample[data.marker_col].dropna().values
            self.s_grid = np.quantile(
                marker_vals, np.linspace(0.05, 0.95, 50)
            )

        # Fitted attributes
        self.ips_weights_ = None
        self.bip_vax_ = None
        self.bip_pbo_ = None
        self.s1_hat_pbo_ = None
        self.s0_hat_vax_ = None
        self.bip_r2_vax_ = None
        self.bip_r2_pbo_ = None
        self.cox_vax_ = None
        self.cox_pbo_ = None
        self.r_vax_ = None
        self.r_pbo_ = None
        self.psve_est_ = None
        self.se_bootstrap_ = None
        self.ci_lower_ = None
        self.ci_upper_ = None
        self._bootstrap = None
        self.warning_collector_ = WarningCollector()

    def fit(self) -> 'PSVECurve':
        """Execute the full Stage 1 estimation pipeline.

        Steps:
        1. Compute IPS weights
        2. Fit BIP models (both directions)
        3. Impute counterfactual markers
        4. Fit Cox models (both arms)
        5. G-computation
        6. PSVE = 1 - r_vax / r_pbo
        7. Bootstrap variance

        Returns
        -------
        self
        """
        self.warning_collector_ = WarningCollector()
        config = self._make_pipeline_config()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self._fit_point_estimate(config)
        self.warning_collector_.add(caught, source='point_estimate')

        # Bootstrap variance
        self._bootstrap = StratifiedBootstrap(
            B=self.n_bootstrap,
            ci_method=self.bootstrap_ci_method,
            alpha=self.alpha,
            n_jobs=self.n_jobs,
            seed=self.seed,
        )
        self._bootstrap.fit(config, self.data)

        for w in self._bootstrap.warning_collector_.warnings_:
            self.warning_collector_.warnings_.append(w)

        self.se_bootstrap_ = self._bootstrap.se()
        self.ci_lower_, self.ci_upper_ = self._bootstrap.ci()

        return self

    def _fit_point_estimate(self, config: dict):
        """Run the point estimation pipeline (Steps 1-6)."""
        marker_col = self.data.marker_col
        covariate_cols = self.data.covariate_cols
        bip_cols = self.data.bip_cols
        feature_cols = bip_cols + covariate_cols

        # Step 1: IPS weights
        ips = IPSSampling().fit(self.data)
        self.ips_weights_ = ips.get_weights()

        phase2 = self.data.phase2_sample
        vax = self.data.vaccine_arm
        pbo = self.data.placebo_arm

        # Step 2: BIP models
        phase2_weights = self.ips_weights_.loc[phase2.index].values

        self.bip_vax_ = LinearBIPModel(
            method=self.bip_regression_method,
            alpha=self.bip_regularization_alpha,
            log_transform_marker=self.log_transform_marker,
        )
        self.bip_vax_.fit(
            phase2[feature_cols], phase2[marker_col].values,
            weights=phase2_weights,
        )
        self.s1_hat_pbo_ = self.bip_vax_.predict(pbo[feature_cols])
        self.bip_r2_vax_ = self.bip_vax_.r2_

        self.bip_pbo_ = LinearBIPModel(
            method=self.bip_regression_method,
            alpha=self.bip_regularization_alpha,
            log_transform_marker=self.log_transform_marker,
        )
        self.bip_pbo_.fit(pbo[feature_cols], pbo[marker_col].values)
        self.s0_hat_vax_ = self.bip_pbo_.predict(vax[feature_cols])
        self.bip_r2_pbo_ = self.bip_pbo_.r2_

        if self.bip_r2_vax_ < 0.2:
            warnings.warn(
                f"[psve_bip] BIP explains only {self.bip_r2_vax_*100:.0f}% "
                f"of S variance in vaccine arm (R²={self.bip_r2_vax_:.2f}). "
                f"Counterfactual imputation is imprecise. PSVE curve estimates "
                f"will have wide ignorance intervals. Consider expanding BIP "
                f"with additional baseline predictors.",
                stacklevel=2,
            )

        # Step 3: Cox models
        vax_fit = vax.copy()
        vax_fit['s0_hat'] = self.s0_hat_vax_
        # Drop s0_hat if near-constant (e.g., naive population with S(0)=0)
        cox_vax_covs = list(covariate_cols)
        if np.std(self.s0_hat_vax_) > 1e-6:
            cox_vax_covs = cox_vax_covs + ['s0_hat']

        self.cox_vax_ = IPWCoxModel(
            marker_col=marker_col, covariate_cols=cox_vax_covs,
            t0=self.data.t0, penalizer=self.penalizer,
        )
        vax_phase2 = vax_fit[vax_fit[self.data.phase2_col] == 1]
        phase2_w = self.ips_weights_.loc[vax_phase2.index].values
        self.cox_vax_.fit(
            vax_phase2, time_col=self.data.time_col,
            event_col=self.data.event_col, weights=phase2_w,
        )

        pbo_fit = pbo.copy()
        pbo_fit['s1_hat'] = self.s1_hat_pbo_
        # Drop observed S(0) if near-constant (naive population)
        cox_pbo_covs = list(covariate_cols)
        pbo_marker_std = np.std(pbo[marker_col].dropna().values)
        if pbo_marker_std > 1e-6:
            cox_pbo_covs = cox_pbo_covs + [marker_col]

        self.cox_pbo_ = IPWCoxModel(
            marker_col='s1_hat', covariate_cols=cox_pbo_covs,
            t0=self.data.t0, penalizer=self.penalizer,
        )
        self.cox_pbo_.fit(
            pbo_fit, time_col=self.data.time_col,
            event_col=self.data.event_col,
        )

        # Step 4: G-computation
        gc_vax = GComputation(self.cox_vax_)
        gc_pbo = GComputation(self.cox_pbo_)

        self.r_vax_ = gc_vax.marginalized_risk(vax_fit, self.s_grid)
        self.r_pbo_ = gc_pbo.marginalized_risk(pbo_fit, self.s_grid)

        # Step 5: PSVE
        with np.errstate(divide='ignore', invalid='ignore'):
            self.psve_est_ = np.where(
                self.r_pbo_ > 0,
                1.0 - self.r_vax_ / self.r_pbo_,
                np.nan,
            )

    def _make_pipeline_config(self) -> dict:
        """Create config dict for bootstrap pipeline."""
        return {
            's_grid': self.s_grid,
            'marker_col': self.data.marker_col,
            'time_col': self.data.time_col,
            'event_col': self.data.event_col,
            'covariate_cols': self.data.covariate_cols,
            'bip_cols': self.data.bip_cols,
            't0': self.data.t0,
            'penalizer': self.penalizer,
            'bip_method': self.bip_regression_method,
            'bip_alpha': self.bip_regularization_alpha,
            'log_transform_marker': self.log_transform_marker,
        }

    def summary(self) -> pd.DataFrame:
        """Return summary DataFrame with PSVE estimates and CIs.

        Returns
        -------
        pd.DataFrame with columns: s1, psve_est, se, ci_lower, ci_upper,
        r_vax, r_pbo
        """
        if self.psve_est_ is None:
            raise RuntimeError("Must call fit() first")
        return pd.DataFrame({
            's1': self.s_grid,
            'psve_est': self.psve_est_,
            'se': self.se_bootstrap_,
            'ci_lower': self.ci_lower_,
            'ci_upper': self.ci_upper_,
            'r_vax': self.r_vax_,
            'r_pbo': self.r_pbo_,
        })

    def plot(self, ax=None, include_ci=True, include_density=True, **kwargs):
        """Plot PSVE curve with CI ribbon.

        Parameters
        ----------
        ax : matplotlib Axes, optional
        include_ci : bool
            Include confidence interval ribbon.
        include_density : bool
            Include marker density rug.
        **kwargs : passed to plot_psve_curve

        Returns
        -------
        matplotlib Figure
        """
        from psve_bip.viz import plot_psve_curve

        marker_values = None
        if include_density:
            marker_values = self.data.phase2_sample[
                self.data.marker_col
            ].dropna().values

        return plot_psve_curve(
            result=self.summary(),
            s_grid=self.s_grid,
            marker_values=marker_values,
            ax=ax,
            include_ci=include_ci,
            include_density=include_density,
            **kwargs,
        )

    def sensitivity_analysis(self, **kwargs):
        """Sensitivity analysis (Stage 2+)."""
        self._check_stage('sensitivity')

    def _check_stage(self, feature_key):
        stage, desc = self.STAGE_MAP[feature_key]
        raise NotImplementedError(
            f"'{desc}' is planned for Stage {stage} of development. "
            f"See the package design document Section 9."
        )

    def __repr__(self):
        fitted = self.psve_est_ is not None
        return (
            f"PSVECurve(mode={self.estimation_mode!r}, "
            f"variance={self.variance_method!r}, "
            f"fitted={fitted})"
        )
