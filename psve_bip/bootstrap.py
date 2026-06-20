"""Stratified bootstrap for PSVE curve standard error estimation."""

import logging
import warnings
from collections import Counter
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from psve_bip.trial_data import TrialData
from psve_bip.two_phase import IPSSampling
from psve_bip.bip_model import LinearBIPModel
from psve_bip.cox_ipw import IPWCoxModel
from psve_bip.gcalc import GComputation

logger = logging.getLogger(__name__)


class WarningCollector:
    """Stores warnings captured during fitting and provides summaries.

    Attributes
    ----------
    warnings_ : list of dict
        Each entry has keys: 'category', 'message', 'source', 'replicate'.
    """

    def __init__(self):
        self.warnings_ = []

    def add(self, caught: list, source: str = '', replicate: Optional[int] = None):
        for w in caught:
            self.warnings_.append({
                'category': w.category.__name__,
                'message': str(w.message),
                'source': source,
                'replicate': replicate,
            })

    @property
    def count(self) -> int:
        return len(self.warnings_)

    def summary(self) -> pd.DataFrame:
        """Return a de-duplicated summary of captured warnings.

        Returns
        -------
        pd.DataFrame with columns: category, message, count, source, replicates
        """
        if not self.warnings_:
            return pd.DataFrame(
                columns=['category', 'message', 'count', 'source', 'replicates']
            )
        grouped = {}
        for w in self.warnings_:
            key = (w['category'], w['message'], w['source'])
            if key not in grouped:
                grouped[key] = {'count': 0, 'replicates': set()}
            grouped[key]['count'] += 1
            if w['replicate'] is not None:
                grouped[key]['replicates'].add(w['replicate'])

        rows = []
        for (cat, msg, src), info in grouped.items():
            reps = sorted(info['replicates']) if info['replicates'] else None
            rows.append({
                'category': cat,
                'message': msg,
                'count': info['count'],
                'source': src,
                'replicates': reps,
            })
        return pd.DataFrame(rows).sort_values('count', ascending=False).reset_index(drop=True)

    def __repr__(self):
        if not self.warnings_:
            return "WarningCollector(0 warnings)"
        cats = Counter(w['category'] for w in self.warnings_)
        parts = [f"{v} {k}" for k, v in cats.most_common()]
        return f"WarningCollector({', '.join(parts)})"


class StratifiedBootstrap:
    """Stratified bootstrap for PSVE curve SE and CI estimation.

    Refits ALL models (IPS weights, BIP models, Cox models, G-computation)
    within each bootstrap replicate. This is essential for correctly
    propagating BIP imputation uncertainty.

    Parameters
    ----------
    B : int
        Number of bootstrap replicates (default 500).
    ci_method : str
        'percentile' (Stage 1) or 'bca' (Stage 2, not yet implemented).
    alpha : float
        CI level (default 0.05 for 95% CI).
    n_jobs : int
        Parallel replicates via joblib (default -1 = all cores).
    seed : int
        Base random seed; replicate b uses seed + b.
    fail_on_error : bool
        If True, raise on replicate failure. If False, skip and log.
    min_events_per_replicate : int
        Minimum events required per replicate (default 10).
    """

    def __init__(
        self,
        B: int = 500,
        ci_method: str = 'percentile',
        alpha: float = 0.05,
        n_jobs: int = -1,
        seed: int = 42,
        fail_on_error: bool = False,
        min_events_per_replicate: int = 10,
    ):
        if ci_method == 'bca':
            raise NotImplementedError(
                "BCa intervals are planned for Stage 2. "
                "Use ci_method='percentile'."
            )
        if ci_method != 'percentile':
            raise ValueError(f"ci_method must be 'percentile', got {ci_method!r}")

        self.B = B
        self.ci_method = ci_method
        self.alpha = alpha
        self.n_jobs = n_jobs
        self.seed = seed
        self.fail_on_error = fail_on_error
        self.min_events_per_replicate = min_events_per_replicate

        self.boot_estimates_ = None
        self.n_successful_ = 0
        self.n_failed_ = 0
        self.warning_collector_ = WarningCollector()

    def fit(self, pipeline_config: dict, data: TrialData) -> 'StratifiedBootstrap':
        """Run B bootstrap replicates with full model refitting.

        Parameters
        ----------
        pipeline_config : dict
            Configuration for the PSVE estimation pipeline. Keys:
            - s_grid: array of marker values
            - bip_method, bip_alpha, log_transform_marker: BIP model params
            - covariate_cols, bip_cols: column lists
            - marker_col, time_col, event_col, phase2_col: column names
            - t0: endpoint time
            - penalizer: Cox penalizer
        data : TrialData
            Trial data object.

        Returns
        -------
        self
        """
        self.warning_collector_ = WarningCollector()

        results = Parallel(n_jobs=self.n_jobs, prefer='threads')(
            delayed(self._run_single_replicate)(b, pipeline_config, data)
            for b in range(self.B)
        )

        successful_estimates = []
        for r in results:
            if r is None:
                continue
            estimate, caught_warnings = r
            successful_estimates.append(estimate)
            self.warning_collector_.add(
                caught_warnings, source='bootstrap', replicate=None
            )

        self.n_successful_ = len(successful_estimates)
        self.n_failed_ = self.B - self.n_successful_

        if self.n_successful_ == 0:
            raise RuntimeError("All bootstrap replicates failed")

        if self.n_failed_ > 0:
            logger.warning(
                f"Bootstrap: {self.n_failed_}/{self.B} replicates failed "
                f"({self.n_successful_} successful)"
            )

        if self.warning_collector_.count > 0:
            logger.info(
                f"Bootstrap: captured {self.warning_collector_.count} warnings "
                f"across {self.n_successful_} replicates (call "
                f".warning_collector_.summary() for details)"
            )

        self.boot_estimates_ = np.array(successful_estimates)
        return self

    def se(self) -> np.ndarray:
        """Standard deviation of bootstrap estimates across replicates."""
        if self.boot_estimates_ is None:
            raise RuntimeError("Must call fit() first")
        return np.std(self.boot_estimates_, axis=0, ddof=1)

    def ci(self) -> Tuple[np.ndarray, np.ndarray]:
        """Percentile confidence interval.

        Returns
        -------
        lower, upper : arrays of shape (len(s_grid),)
        """
        if self.boot_estimates_ is None:
            raise RuntimeError("Must call fit() first")
        lower = np.percentile(
            self.boot_estimates_, 100 * self.alpha / 2, axis=0
        )
        upper = np.percentile(
            self.boot_estimates_, 100 * (1 - self.alpha / 2), axis=0
        )
        return lower, upper

    def _run_single_replicate(
        self, b: int, config: dict, data: TrialData
    ) -> Optional[Tuple[np.ndarray, list]]:
        """Run one bootstrap replicate with full model refitting."""
        rng = np.random.default_rng(self.seed + b)

        try:
            boot_df = self._stratified_resample(data, rng)

            boot_data = TrialData.from_dataframe(boot_df, **data.schema)

            if boot_data.n_events_vax < self.min_events_per_replicate:
                return None

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                psve_est = _run_psve_pipeline(config, boot_data)
            return psve_est, caught

        except Exception as e:
            if self.fail_on_error:
                raise
            logger.debug(f"Bootstrap replicate {b} failed: {e}")
            return None

    def _stratified_resample(
        self, data: TrialData, rng: np.random.Generator
    ) -> pd.DataFrame:
        """Resample within two-phase sampling strata."""
        df = data.df
        vax = df[df[data.arm_col] == 1]
        pbo = df[df[data.arm_col] == 0]

        strata = {
            'vax_case': vax[
                (vax[data.event_col] == 1) & (vax[data.phase2_col] == 1)
            ],
            'vax_subcohort': vax[
                (vax[data.event_col] == 0) & (vax[data.phase2_col] == 1)
            ],
            'vax_phase1only': vax[
                (vax[data.event_col] == 0) & (vax[data.phase2_col] == 0)
            ],
            'placebo': pbo,
        }

        resampled = []
        for name, stratum_df in strata.items():
            n = len(stratum_df)
            if n == 0:
                continue
            idx = rng.choice(stratum_df.index, size=n, replace=True)
            resampled.append(stratum_df.loc[idx])

        return pd.concat(resampled, ignore_index=True)


def _run_psve_pipeline(config: dict, data: TrialData) -> np.ndarray:
    """Run the full PSVE estimation pipeline on given data.

    This is the internal pipeline that gets called for each bootstrap
    replicate, refitting everything from scratch.
    """
    s_grid = config['s_grid']
    marker_col = config['marker_col']
    time_col = config['time_col']
    event_col = config['event_col']
    covariate_cols = config['covariate_cols']
    bip_cols = config['bip_cols']
    t0 = config['t0']
    penalizer = config.get('penalizer', 0.01)
    bip_method = config.get('bip_method', 'ridge')
    bip_alpha = config.get('bip_alpha', 'auto')
    log_transform = config.get('log_transform_marker', True)

    feature_cols = bip_cols + covariate_cols

    # Step 1: IPS weights
    ips = IPSSampling().fit(data)
    ips_weights = ips.get_weights()

    # Step 2: BIP models (both directions)
    phase2 = data.phase2_sample
    vax = data.vaccine_arm
    pbo = data.placebo_arm

    # Vaccine arm BIP model: predict S(1) from (BIP, X)
    phase2_weights = ips_weights.loc[phase2.index].values
    bip_vax = LinearBIPModel(
        method=bip_method, alpha=bip_alpha,
        log_transform_marker=log_transform,
    )
    bip_vax.fit(phase2[feature_cols], phase2[marker_col].values, weights=phase2_weights)
    s1_hat_pbo = bip_vax.predict(pbo[feature_cols])

    # Placebo arm BIP model: predict S(0) from (BIP, X)
    bip_pbo = LinearBIPModel(
        method=bip_method, alpha=bip_alpha,
        log_transform_marker=log_transform,
    )
    bip_pbo.fit(pbo[feature_cols], pbo[marker_col].values)
    s0_hat_vax = bip_pbo.predict(vax[feature_cols])

    # Step 3: Cox models
    # Vaccine arm: marker = observed S, covariate = imputed S(0)
    vax_fit = vax.copy()
    vax_fit['s0_hat'] = s0_hat_vax
    # Drop s0_hat if near-constant (e.g., naive population with S(0)=0)
    cox_vax_covs = list(covariate_cols)
    if np.std(s0_hat_vax) > 1e-6:
        cox_vax_covs = cox_vax_covs + ['s0_hat']

    cox_vax = IPWCoxModel(
        marker_col=marker_col, covariate_cols=cox_vax_covs,
        t0=t0, penalizer=penalizer,
    )
    # Only fit on phase-2 participants (who have observed S)
    vax_phase2 = vax_fit[vax_fit[data.phase2_col] == 1]
    phase2_w = ips_weights.loc[vax_phase2.index].values
    cox_vax.fit(vax_phase2, time_col=time_col, event_col=event_col, weights=phase2_w)

    # Placebo arm: marker = imputed S(1), covariate = observed S(0)
    pbo_fit = pbo.copy()
    pbo_fit['s1_hat'] = s1_hat_pbo
    # Drop observed S(0) if near-constant (naive population)
    cox_pbo_covs = list(covariate_cols)
    pbo_marker_std = np.std(pbo[marker_col].dropna().values)
    if pbo_marker_std > 1e-6:
        cox_pbo_covs = cox_pbo_covs + [marker_col]

    cox_pbo = IPWCoxModel(
        marker_col='s1_hat', covariate_cols=cox_pbo_covs,
        t0=t0, penalizer=penalizer,
    )
    cox_pbo.fit(pbo_fit, time_col=time_col, event_col=event_col)

    # Step 4: G-computation
    gc_vax = GComputation(cox_vax)
    gc_pbo = GComputation(cox_pbo)

    r_vax = gc_vax.marginalized_risk(vax_fit, s_grid)
    r_pbo = gc_pbo.marginalized_risk(pbo_fit, s_grid)

    # Step 5: PSVE
    with np.errstate(divide='ignore', invalid='ignore'):
        psve = np.where(r_pbo > 0, 1.0 - r_vax / r_pbo, np.nan)

    return psve
