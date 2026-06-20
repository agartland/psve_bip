import pytest
import numpy as np
from psve_bip.breslow import BreslowEstimator


class TestBreslowEstimator:
    def test_unweighted_beta_zero_matches_nelson_aalen(self):
        """With unit weights and beta=0, Breslow = Nelson-Aalen."""
        rng = np.random.default_rng(42)
        n = 500
        times = rng.exponential(10, n)
        events = rng.binomial(1, 0.7, n)
        lp = np.zeros(n)

        be = BreslowEstimator().fit(times, events, lp)

        # Manual Nelson-Aalen
        order = np.argsort(times)
        sorted_t = times[order]
        sorted_e = events[order]
        na_cumhaz = 0.0
        for i in range(len(sorted_t)):
            if sorted_e[i] == 1:
                risk_set_size = n - i
                na_cumhaz += 1.0 / risk_set_size

        # Compare at the last event time
        last_event_time = be.unique_times_[-1]
        breslow_val = be.cumulative_hazard_at(last_event_time)

        # Recompute NA at last event time for comparison
        na_at_last = 0.0
        for i in range(len(sorted_t)):
            if sorted_e[i] == 1 and sorted_t[i] <= last_event_time:
                risk_set_size = n - i
                na_at_last += 1.0 / risk_set_size

        assert breslow_val == pytest.approx(na_at_last, rel=0.01)

    def test_survival_in_01(self):
        rng = np.random.default_rng(42)
        n = 200
        times = rng.exponential(10, n)
        events = rng.binomial(1, 0.5, n)
        lp = rng.normal(0, 0.5, n)

        be = BreslowEstimator().fit(times, events, lp)

        for t in [5.0, 10.0, 20.0]:
            for lp_val in [-1.0, 0.0, 1.0]:
                s = be.survival_function(t, lp_val)
                assert 0.0 <= s <= 1.0

    def test_survival_decreases_with_time(self):
        rng = np.random.default_rng(42)
        n = 200
        times = rng.exponential(10, n)
        events = rng.binomial(1, 0.5, n)
        lp = np.zeros(n)

        be = BreslowEstimator().fit(times, events, lp)

        s_early = be.survival_function(5.0, 0.0)
        s_late = be.survival_function(20.0, 0.0)
        assert s_early >= s_late

    def test_higher_lp_lower_survival(self):
        rng = np.random.default_rng(42)
        n = 200
        times = rng.exponential(10, n)
        events = rng.binomial(1, 0.5, n)
        lp = np.zeros(n)

        be = BreslowEstimator().fit(times, events, lp)

        t = 10.0
        s_low = be.survival_function(t, -1.0)
        s_high = be.survival_function(t, 1.0)
        assert s_low > s_high

    def test_weighted_breslow(self):
        rng = np.random.default_rng(42)
        n = 200
        times = rng.exponential(10, n)
        events = rng.binomial(1, 0.5, n)
        lp = np.zeros(n)
        weights = rng.uniform(0.5, 2.0, n)

        be_w = BreslowEstimator().fit(times, events, lp, weights=weights)
        be_u = BreslowEstimator().fit(times, events, lp)

        # Weighted and unweighted should differ
        t = 10.0
        assert be_w.cumulative_hazard_at(t) != pytest.approx(
            be_u.cumulative_hazard_at(t), rel=0.01
        )

    def test_vectorized_matches_scalar(self):
        rng = np.random.default_rng(42)
        n = 100
        times = rng.exponential(10, n)
        events = rng.binomial(1, 0.5, n)
        lp_fit = np.zeros(n)

        be = BreslowEstimator().fit(times, events, lp_fit)

        lp_test = np.array([-1.0, 0.0, 0.5, 1.0])
        t = 10.0
        vec_result = be.survival_function_vectorized(t, lp_test)
        scalar_results = np.array([be.survival_function(t, lp) for lp in lp_test])
        np.testing.assert_allclose(vec_result, scalar_results)

    def test_before_first_event_zero_hazard(self):
        times = np.array([5.0, 10.0, 15.0])
        events = np.array([1, 0, 1])
        lp = np.zeros(3)

        be = BreslowEstimator().fit(times, events, lp)
        assert be.cumulative_hazard_at(3.0) == 0.0

    def test_no_events(self):
        times = np.array([5.0, 10.0, 15.0])
        events = np.array([0, 0, 0])
        lp = np.zeros(3)

        be = BreslowEstimator().fit(times, events, lp)
        assert len(be.unique_times_) == 0
        assert be.cumulative_hazard_at(10.0) == 0.0
