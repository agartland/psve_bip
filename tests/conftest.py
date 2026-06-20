import pytest
import numpy as np
import pandas as pd


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow", action="store_true", default=False,
        help="run slow simulation tests"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="need --run-slow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def simple_trial_df():
    """A minimal valid trial DataFrame for testing."""
    rng = np.random.default_rng(42)
    n = 200
    arm = np.array([1] * 100 + [0] * 100)
    time = rng.exponential(scale=300, size=n).clip(min=60)
    event = rng.binomial(1, 0.1, size=n)
    bip = rng.normal(0, 1, size=n)
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.binomial(1, 0.5, size=n).astype(float)

    s_obs = rng.normal(0.5, 0.3, size=n).clip(0, 1)

    phase2 = np.ones(n, dtype=int)
    # In vaccine arm, only sample 40% of non-cases into phase 2
    vax_noncase = (arm == 1) & (event == 0)
    phase2_mask = rng.random(n) < 0.4
    phase2[vax_noncase & ~phase2_mask] = 0

    s_with_missing = s_obs.copy()
    s_with_missing[(arm == 1) & (phase2 == 0)] = np.nan

    return pd.DataFrame({
        'arm': arm,
        'time': time,
        'event': event,
        'S': s_with_missing,
        'phase2': phase2,
        'BIP': bip,
        'X1': x1,
        'X2': x2,
    })
