import pytest
import numpy as np
import pandas as pd

from psve_bip.trial_data import TrialData


def _make_df(n=200, seed=42):
    rng = np.random.default_rng(seed)
    arm = np.array([1] * (n // 2) + [0] * (n // 2))
    time = rng.exponential(300, n).clip(min=60)
    event = rng.binomial(1, 0.1, n)
    s = rng.normal(0.5, 0.3, n).clip(0, 1)
    phase2 = np.ones(n, dtype=int)
    vax_noncase = (arm == 1) & (event == 0)
    phase2[vax_noncase & (rng.random(n) > 0.4)] = 0
    s_obs = s.copy()
    s_obs[(arm == 1) & (phase2 == 0)] = np.nan
    return pd.DataFrame({
        'arm': arm, 'time': time, 'event': event, 'S': s_obs,
        'phase2': phase2, 'BIP': rng.normal(0, 1, n),
        'X1': rng.normal(0, 1, n), 'X2': rng.binomial(1, 0.5, n).astype(float),
    })


def _make_td(df=None, **overrides):
    if df is None:
        df = _make_df()
    kwargs = dict(
        df=df, arm_col='arm', time_col='time', event_col='event',
        marker_col='S', phase2_col='phase2', bip_col='BIP',
        covariate_cols=['X1', 'X2'], t0=365.0, tau=57.0,
    )
    kwargs.update(overrides)
    return TrialData(**kwargs)


class TestTrialDataConstruction:
    def test_valid_construction(self):
        td = _make_td()
        assert td.n_vax == 100
        assert td.n_pbo == 100
        assert td.n_vax + td.n_pbo == 200

    def test_missing_column_raises(self):
        df = _make_df().drop(columns=['BIP'])
        with pytest.raises(ValueError, match="Missing columns"):
            _make_td(df=df)

    def test_invalid_arm_values_raises(self):
        df = _make_df()
        df.loc[0, 'arm'] = 2
        with pytest.raises(ValueError, match="arm_col"):
            _make_td(df=df)

    def test_negative_time_raises(self):
        df = _make_df()
        df.loc[0, 'time'] = -1
        with pytest.raises(ValueError, match="positive"):
            _make_td(df=df)

    def test_invalid_event_raises(self):
        df = _make_df()
        df.loc[0, 'event'] = 3
        with pytest.raises(ValueError, match="event_col"):
            _make_td(df=df)

    def test_nan_bip_raises(self):
        df = _make_df()
        df.loc[0, 'BIP'] = np.nan
        with pytest.raises(ValueError, match="BIP.*NaN"):
            _make_td(df=df)

    def test_nan_covariate_raises(self):
        df = _make_df()
        df.loc[0, 'X1'] = np.nan
        with pytest.raises(ValueError, match="X1.*NaN"):
            _make_td(df=df)

    def test_t0_le_tau_raises(self):
        with pytest.raises(ValueError, match="t0.*tau"):
            _make_td(t0=50.0, tau=57.0)

    def test_pre_marker_events_raise(self):
        df = _make_df()
        df.loc[0, 'time'] = 30.0
        with pytest.raises(ValueError, match="tau"):
            _make_td(df=df)

    def test_bip_as_list(self):
        df = _make_df()
        df['BIP2'] = df['BIP'] * 0.5
        td = _make_td(df=df, bip_col=['BIP', 'BIP2'])
        assert td.bip_cols == ['BIP', 'BIP2']

    def test_bip_as_string_normalizes(self):
        td = _make_td()
        assert td.bip_cols == ['BIP']


class TestTrialDataProperties:
    def test_vaccine_arm(self):
        td = _make_td()
        vax = td.vaccine_arm
        assert (vax['arm'] == 1).all()
        assert len(vax) == td.n_vax

    def test_placebo_arm(self):
        td = _make_td()
        pbo = td.placebo_arm
        assert (pbo['arm'] == 0).all()
        assert len(pbo) == td.n_pbo

    def test_phase2_sample(self):
        td = _make_td()
        ph2 = td.phase2_sample
        assert (ph2['arm'] == 1).all()
        assert (ph2['phase2'] == 1).all()
        assert len(ph2) <= td.n_vax

    def test_event_counts(self):
        td = _make_td()
        assert td.n_events_vax >= 0
        assert td.n_events_pbo >= 0
        assert td.n_events_vax + td.n_events_pbo == td.df['event'].sum()

    def test_schema_roundtrip(self):
        td1 = _make_td()
        td2 = TrialData.from_dataframe(td1.df, **td1.schema)
        assert td2.n_vax == td1.n_vax
        assert td2.n_pbo == td1.n_pbo
        assert td2.t0 == td1.t0
        assert td2.tau == td1.tau
        assert td2.bip_cols == td1.bip_cols

    def test_repr(self):
        td = _make_td()
        r = repr(td)
        assert "TrialData" in r
        assert "n_vax=" in r
