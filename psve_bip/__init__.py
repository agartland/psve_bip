"""psve_bip - Principal Stratum Controlled Vaccine Efficacy

Estimating VE curves as a function of post-vaccination immune biomarkers
in non-naive trial populations with imperfect baseline immunogenicity
predictors (BIPs).
"""

__version__ = '0.1.0'


def __getattr__(name):
    if name == 'TrialData':
        from psve_bip.trial_data import TrialData
        return TrialData
    if name == 'PSVECurve':
        from psve_bip.psve_curve import PSVECurve
        return PSVECurve
    if name == 'LinearBIPModel':
        from psve_bip.bip_model import LinearBIPModel
        return LinearBIPModel
    if name == 'WarningCollector':
        from psve_bip.bootstrap import WarningCollector
        return WarningCollector
    raise AttributeError(f"module 'psve_bip' has no attribute {name!r}")


__all__ = [
    'TrialData',
    'PSVECurve',
    'LinearBIPModel',
    'WarningCollector',
    '__version__',
]
