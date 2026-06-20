"""Validated container for vaccine trial data."""

from typing import List, Optional, Union

import numpy as np
import pandas as pd


class TrialData:
    """Container for vaccine trial data. Validates structure on construction.

    Parameters
    ----------
    df : pd.DataFrame
        One row per participant. Must contain all required columns.
    arm_col : str
        Column name for treatment arm (1=vaccine, 0=placebo).
    time_col : str
        Column name for observed follow-up time (min(T, C)).
    event_col : str
        Column name for event indicator (1=event, 0=censored).
    marker_col : str
        Column name for post-vaccination biomarker S.
        May be NaN for phase-one-only participants in vaccine arm.
    phase2_col : str
        Column name for phase-two sampling indicator Z (1=S measured).
    bip_col : str or list of str
        Column name(s) for baseline immunogenicity predictor(s).
    covariate_cols : list of str
        Column names for baseline covariates X.
    t0 : float
        Study endpoint time of interest.
    tau : float
        Marker measurement time (must be < t0).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        arm_col: str,
        time_col: str,
        event_col: str,
        marker_col: str,
        phase2_col: str,
        bip_col: Union[str, List[str]],
        covariate_cols: List[str],
        t0: float,
        tau: float,
    ):
        self.df = df.copy().reset_index(drop=True)
        self.arm_col = arm_col
        self.time_col = time_col
        self.event_col = event_col
        self.marker_col = marker_col
        self.phase2_col = phase2_col
        self._bip_col = [bip_col] if isinstance(bip_col, str) else list(bip_col)
        self.covariate_cols = list(covariate_cols)
        self.t0 = float(t0)
        self.tau = float(tau)

        self._validate()

    def _validate(self):
        required_cols = (
            [self.arm_col, self.time_col, self.event_col,
             self.marker_col, self.phase2_col]
            + self._bip_col
            + self.covariate_cols
        )
        missing = [c for c in required_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns in DataFrame: {missing}")

        arm_vals = set(self.df[self.arm_col].unique())
        if not arm_vals.issubset({0, 1}):
            raise ValueError(
                f"arm_col '{self.arm_col}' must contain only 0 and 1, "
                f"got {arm_vals}"
            )

        if (self.df[self.time_col] <= 0).any():
            raise ValueError(f"time_col '{self.time_col}' must be positive")

        event_vals = set(self.df[self.event_col].unique())
        if not event_vals.issubset({0, 1}):
            raise ValueError(
                f"event_col '{self.event_col}' must contain only 0 and 1, "
                f"got {event_vals}"
            )

        for col in self._bip_col:
            if self.df[col].isna().any():
                raise ValueError(f"BIP column '{col}' must not contain NaN")

        for col in self.covariate_cols:
            if self.df[col].isna().any():
                raise ValueError(
                    f"Covariate column '{col}' must not contain NaN"
                )

        if self.t0 <= self.tau:
            raise ValueError(
                f"t0 ({self.t0}) must be greater than tau ({self.tau})"
            )
        if self.tau <= 0:
            raise ValueError(f"tau must be positive, got {self.tau}")

        if (self.df[self.time_col] < self.tau).any():
            raise ValueError(
                f"All follow-up times must be >= tau ({self.tau}). "
                f"No pre-marker events allowed."
            )

        phase2_vax = self.df[
            (self.df[self.arm_col] == 1) & (self.df[self.phase2_col] == 1)
        ]
        if phase2_vax[self.marker_col].isna().all():
            raise ValueError(
                "All phase-2 vaccine arm marker values are NaN"
            )

    @property
    def bip_cols(self) -> List[str]:
        return self._bip_col

    @property
    def vaccine_arm(self) -> pd.DataFrame:
        return self.df[self.df[self.arm_col] == 1].copy()

    @property
    def placebo_arm(self) -> pd.DataFrame:
        return self.df[self.df[self.arm_col] == 0].copy()

    @property
    def phase2_sample(self) -> pd.DataFrame:
        return self.df[
            (self.df[self.arm_col] == 1) & (self.df[self.phase2_col] == 1)
        ].copy()

    @property
    def n_vax(self) -> int:
        return int((self.df[self.arm_col] == 1).sum())

    @property
    def n_pbo(self) -> int:
        return int((self.df[self.arm_col] == 0).sum())

    @property
    def n_events_vax(self) -> int:
        vax = self.df[self.arm_col] == 1
        return int(self.df.loc[vax, self.event_col].sum())

    @property
    def n_events_pbo(self) -> int:
        pbo = self.df[self.arm_col] == 0
        return int(self.df.loc[pbo, self.event_col].sum())

    @property
    def schema(self) -> dict:
        """Dict of constructor kwargs (excluding df) for bootstrap cloning."""
        return dict(
            arm_col=self.arm_col,
            time_col=self.time_col,
            event_col=self.event_col,
            marker_col=self.marker_col,
            phase2_col=self.phase2_col,
            bip_col=self._bip_col,
            covariate_cols=self.covariate_cols,
            t0=self.t0,
            tau=self.tau,
        )

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, **schema) -> 'TrialData':
        """Construct from DataFrame and schema dict."""
        return cls(df=df, **schema)

    def __repr__(self):
        return (
            f"TrialData(n_vax={self.n_vax}, n_pbo={self.n_pbo}, "
            f"n_events_vax={self.n_events_vax}, n_events_pbo={self.n_events_pbo}, "
            f"phase2={len(self.phase2_sample)})"
        )
