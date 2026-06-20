"""Stub classes for features planned in Stages 2-6.

All classes raise NotImplementedError in every method with a message
referencing the target stage. This ensures the full API surface is
discoverable and the package structure does not need restructuring
in later stages.
"""


def _not_implemented(stage, description):
    raise NotImplementedError(
        f"'{description}' is planned for Stage {stage} of development. "
        f"See the package design document Section 9 for the roadmap."
    )


# --- Stage 2: Robustness, Diagnostics, Sensitivity ---

class ConfidenceBands:
    """Uniform confidence bands via bootstrap supremum distribution (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "Uniform confidence bands")


class EValue:
    """E-value and conservative bounds from Gilbert et al. 2022 (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "E-value sensitivity analysis")


class BiasFunction:
    """Bias function: RR_UD, RR_EU parametrization (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "Bias function analysis")


class BIPIgnorance:
    """Ignorance intervals over BIP model specifications (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "BIP ignorance intervals")


class MixedBIP:
    """Alpha-parametrization sensitivity for mixed BIP (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "Mixed BIP sensitivity analysis")


class CVECurve:
    """Controlled Vaccine Efficacy curve for comparison (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "CVE curve estimation")


class CRCurve:
    """Controlled Risk curve (Stage 2)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(2, "Controlled Risk curve estimation")


# --- Stage 3: Flexible Outcome Modeling ---

class NaturalCubicSplineBasis:
    """Natural cubic spline basis construction (Stage 3)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(3, "Natural cubic spline basis")


class KFoldCrossFitter:
    """K-fold cross-fitting for honest OOF predictions (Stage 3)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(3, "K-fold cross-fitting")


# --- Stage 4: Flexible BIP Modeling ---

class SuperLearnerBIP:
    """SuperLearner cross-validated ensemble for BIP imputation (Stage 4)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(4, "SuperLearner BIP imputation")


# --- Stage 5: Analytic Variance ---

class AnalyticVariance:
    """Influence-function-based variance estimation (Stage 5)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(5, "Analytic influence-function variance")


class CoxInfluenceFunction:
    """phi_beta, phi_Lambda from Kenny et al. 2025 (Stage 5)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(5, "Cox parameter influence functions")


class IPSInfluenceFunction:
    """phi_ips: IPS weight estimation influence function (Stage 5)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(5, "IPS weight influence function")


class PSVEInfluenceFunction:
    """phi_psve: combined PSVE influence function (Stage 5)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(5, "PSVE influence function")


# --- Stage 6: TMLE + BIP Influence Function ---

class SurvivalTMLE:
    """TMLE targeting step for doubly robust PSVE (Stage 6)."""
    def __init__(self, *args, **kwargs):
        _not_implemented(6, "Survival TMLE targeting")


class BIPInfluenceFunction:
    """phi_bip: BIP imputation model influence function (Stage 6).

    This component requires original theoretical derivation not yet
    available in the literature.
    """
    def __init__(self, *args, **kwargs):
        _not_implemented(6, "BIP imputation influence function")
