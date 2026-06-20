"""Data generating processes and simulation utilities for Stage 1 tests.

Implements the DGP specification from design document Section 6.2.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.special import expit

from psve_bip.trial_data import TrialData


@dataclass
class DGPParameters:
    n_vax: int = 1000
    n_pbo: int = 1000
    t0: float = 365.0
    tau: float = 57.0
    event_rate_pbo: float = 0.10

    # Marker distribution
    s0_dist: str = 'beta'
    s0_params: Optional[dict] = field(default_factory=lambda: {'a': 2, 'b': 5})

    # Vaccine effect on marker
    delta_s: float = 0.5

    # True BIP-S relationship
    bip_r2: float = 0.6
    bip_u_fraction: float = 0.0

    # True S-T causal relationship
    s_t_form: str = 'linear'
    s_t_beta: float = -2.0

    # Unmeasured confounding
    u_magnitude: float = 0.0

    # Two-phase sampling
    phase2_fraction: float = 0.20
    phase2_all_cases: bool = True


def gamma_s(s: np.ndarray, form: str, beta: float) -> np.ndarray:
    """True log-hazard contribution of marker."""
    if form == 'linear':
        return beta * s
    elif form == 'cubic':
        return beta * s ** 3
    elif form == 'sigmoid':
        return beta * expit(10 * s - 5)
    else:
        raise ValueError(f"Unknown s_t_form: {form}")


def simulate_trial(params: DGPParameters, seed: int) -> pd.DataFrame:
    """Generate a simulated vaccine trial dataset.

    Returns DataFrame with columns: arm, time, event, S, phase2, BIP,
    X1, X2, X3, S0_true, S1_true.
    """
    rng = np.random.default_rng(seed)
    n_total = params.n_vax + params.n_pbo

    # Baseline covariates
    X = rng.multivariate_normal(
        mean=[0, 0, 0], cov=np.eye(3), size=n_total
    )

    # Unmeasured confounder
    U = rng.normal(0, params.u_magnitude, size=n_total)

    # BIP: combination of U proxy and treatment predictor
    bip_u_component = params.bip_u_fraction * U
    bip_x_component = np.sqrt(params.bip_r2) * X[:, 0]
    bip_noise_scale = np.sqrt(max(0.01, 1.0 - params.bip_r2))
    bip_noise = rng.normal(0, bip_noise_scale, size=n_total)
    BIP = bip_u_component + bip_x_component + bip_noise

    # S(0): baseline marker level
    if params.s0_dist == 'point_mass_zero':
        S0 = np.zeros(n_total)
    elif params.s0_dist == 'beta':
        a = params.s0_params['a']
        b = params.s0_params['b']
        S0 = rng.beta(a, b, n_total)
    elif params.s0_dist == 'truncnorm':
        S0 = rng.normal(0.3, 0.15, n_total).clip(0, 1)
    else:
        raise ValueError(f"Unknown s0_dist: {params.s0_dist}")

    # S(1): vaccine-boosted marker
    S1 = S0 + params.delta_s + U * 0.3 + 0.3 * BIP + rng.normal(0, 0.3, n_total)
    S1 = np.clip(S1, 0.01, 1.0)

    # Baseline hazard calibrated to target event rate
    beta_X = np.array([0.2, -0.1, 0.1])
    baseline_log_hazard = np.log(-np.log(1 - params.event_rate_pbo))

    # Vaccine arm event times
    log_hazard_vax = (
        baseline_log_hazard
        + gamma_s(S1, params.s_t_form, params.s_t_beta)
        + X @ beta_X
        + U * 0.2
    )
    T1 = rng.exponential(np.exp(-log_hazard_vax) * params.t0)

    # Placebo arm event times (S does not causally protect in placebo)
    log_hazard_pbo = baseline_log_hazard + X @ beta_X + U * 0.2
    T0 = rng.exponential(np.exp(-log_hazard_pbo) * params.t0)

    # Treatment assignment
    arm = np.zeros(n_total, dtype=int)
    arm[:params.n_vax] = 1
    rng.shuffle(arm)

    # Observed outcomes
    T_obs = np.where(arm == 1, T1, T0)
    S_obs = np.where(arm == 1, S1, S0)

    # Right censoring (uniform, calibrated to give some censoring)
    C = rng.uniform(params.tau, params.t0 * 2, size=n_total)
    Y_obs = np.minimum(T_obs, C)
    Delta = (T_obs <= C).astype(int)

    # Enforce no pre-marker events
    Y_obs = np.maximum(Y_obs, params.tau)

    # Two-phase sampling in vaccine arm
    phase2 = np.ones(n_total, dtype=int)
    vax_noncase = (arm == 1) & (Delta == 0)
    phase2_sample_mask = rng.random(n_total) < params.phase2_fraction
    phase2[vax_noncase & ~phase2_sample_mask] = 0

    # Mask marker for phase-1-only vaccine participants
    S_observed = S_obs.copy()
    S_observed[(arm == 1) & (phase2 == 0)] = np.nan

    return pd.DataFrame({
        'arm': arm,
        'time': Y_obs,
        'event': Delta,
        'S': S_observed,
        'phase2': phase2,
        'BIP': BIP,
        'X1': X[:, 0],
        'X2': X[:, 1],
        'X3': X[:, 2],
        'S0_true': S0,
        'S1_true': S1,
    })


def make_trial_data(params: DGPParameters, seed: int) -> TrialData:
    """Simulate trial and wrap in TrialData."""
    df = simulate_trial(params, seed)
    return TrialData(
        df=df, arm_col='arm', time_col='time', event_col='event',
        marker_col='S', phase2_col='phase2', bip_col='BIP',
        covariate_cols=['X1', 'X2', 'X3'], t0=params.t0, tau=params.tau,
    )


# Pre-defined test scenarios
NULL_NAIVE = DGPParameters(
    n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
    s0_dist='point_mass_zero', s0_params=None,
    delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
    s_t_form='linear', s_t_beta=0.0,
    u_magnitude=0.0,
)

NULL_NONNATIVE = DGPParameters(
    n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
    s0_dist='beta', s0_params={'a': 2, 'b': 5},
    delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.3,
    s_t_form='linear', s_t_beta=0.0,
    u_magnitude=0.0,
)

LINEAR_SMALL_SIMPLE = DGPParameters(
    n_vax=300, n_pbo=300, event_rate_pbo=0.10,
    s0_dist='beta', s0_params={'a': 2, 'b': 5},
    delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
    s_t_form='linear', s_t_beta=-2.0,
    u_magnitude=0.0,
)

LINEAR_LARGE = DGPParameters(
    n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
    s0_dist='beta', s0_params={'a': 2, 'b': 5},
    delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
    s_t_form='linear', s_t_beta=-2.0,
    u_magnitude=0.0,
)

BIP_REFIT_COMPARISON = DGPParameters(
    n_vax=500, n_pbo=500, event_rate_pbo=0.10,
    s0_dist='beta', s0_params={'a': 2, 'b': 5},
    delta_s=0.5, bip_r2=0.7, bip_u_fraction=0.0,
    s_t_form='linear', s_t_beta=-2.0,
    u_magnitude=0.0,
)
