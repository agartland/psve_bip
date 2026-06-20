import pytest
import numpy as np
import pandas as pd

from psve_bip.trial_data import TrialData
from psve_bip.two_phase import IPSSampling


def _make_td(n_vax=100, n_pbo=100, phase2_frac=0.4, seed=42):
    rng = np.random.default_rng(seed)
    n = n_vax + n_pbo
    arm = np.array([1] * n_vax + [0] * n_pbo)
    event = rng.binomial(1, 0.1, n)
    time = rng.exponential(300, n).clip(min=60)
    s = rng.normal(0.5, 0.3, n).clip(0, 1)
    bip = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)

    # All cases sampled; fraction of non-cases sampled
    phase2 = np.ones(n, dtype=int)
    vax_noncase = (arm == 1) & (event == 0)
    phase2[vax_noncase & (rng.random(n) > phase2_frac)] = 0

    s_obs = s.copy()
    s_obs[(arm == 1) & (phase2 == 0)] = np.nan

    df = pd.DataFrame({
        'arm': arm, 'time': time, 'event': event, 'S': s_obs,
        'phase2': phase2, 'BIP': bip, 'X1': x1,
    })
    return TrialData(
        df=df, arm_col='arm', time_col='time', event_col='event',
        marker_col='S', phase2_col='phase2', bip_col='BIP',
        covariate_cols=['X1'], t0=365.0, tau=57.0,
    )


class TestIPSSampling:
    def test_weights_are_reciprocal_of_sampling_fraction(self):
        td = _make_td()
        ips = IPSSampling().fit(td)
        weights = ips.get_weights()
        vax = td.vaccine_arm

        # Cases: all sampled -> weight = 1.0
        cases = vax[vax['event'] == 1]
        if len(cases) > 0:
            for idx in cases.index:
                assert weights.loc[idx] == pytest.approx(1.0)

    def test_weight_sum_equals_phase1_size(self):
        td = _make_td()
        ips = IPSSampling().fit(td)
        weights = ips.get_weights()
        vax = td.vaccine_arm

        # Within each stratum, sum of weights = stratum size
        for event_val, group in vax.groupby('event'):
            stratum_weights = weights.loc[group.index]
            phase2_mask = group['phase2'] == 1
            weighted_sum = stratum_weights[phase2_mask].sum()
            assert weighted_sum == pytest.approx(len(group), rel=0.01)

    def test_all_sampled_gives_unit_weights(self):
        td = _make_td(phase2_frac=1.0)
        ips = IPSSampling().fit(td)
        weights = ips.get_weights()
        assert (weights == 1.0).all()

    def test_extreme_weight_warning(self):
        td = _make_td(phase2_frac=0.02)
        with pytest.warns(UserWarning, match="Extreme IPS weight"):
            IPSSampling(max_weight=5.0).fit(td)

    def test_get_weights_before_fit_raises(self):
        ips = IPSSampling()
        with pytest.raises(RuntimeError):
            ips.get_weights()

    def test_strata_probs_stored(self):
        td = _make_td()
        ips = IPSSampling().fit(td)
        assert isinstance(ips.strata_probs_, dict)
        assert len(ips.strata_probs_) > 0
        for val in ips.strata_probs_.values():
            assert 0 < val <= 1.0
