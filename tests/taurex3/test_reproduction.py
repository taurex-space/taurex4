"""Reproduce TauREx 3 forward-model results with TauREx 4.

The reference archive in ``tests/fixtures/taurex3/transmission_baseline.npz``
was produced by TauREx 3.4.0 with ``generate_baseline.py``. These tests rebuild
the same models with TauREx 4 and compare both the shared NumPy forward model
and the differentiable JAX model against that reference.
"""

from pathlib import Path

import numpy as np
import pytest


BASELINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "taurex3"
    / "transmission_baseline.npz"
)

CASES = ("default", "absorbing", "thin", "npoint")
# Saturated transmission underflows, so the depth is compared with enough
# headroom for platform variation; the unsaturated cases match much tighter.
SPECTRUM_TOLERANCE = {
    "default": 1e-7,
    "absorbing": 1e-12,
    "thin": 1e-12,
    "npoint": 1e-7,
}


@pytest.fixture(scope="module")
def baseline():
    """Load the committed TauREx 3 reference arrays."""
    with np.load(BASELINE_PATH, allow_pickle=False) as data:
        yield {key: data[key] for key in data.files}


def test_baseline_was_generated_with_taurex3(baseline, observation):
    """The reference archive records the implementation that produced it."""
    assert baseline["taurex_version"].item() == "3.4.0"
    assert tuple(str(name) for name in baseline["case_names"]) == CASES
    np.testing.assert_array_equal(
        observation.wavelengthGrid, baseline["obs_wavelength"]
    )
    np.testing.assert_array_equal(observation.spectrum, baseline["obs_spectrum"])
    np.testing.assert_array_equal(observation.errorBar, baseline["obs_error"])


@pytest.mark.parametrize("case", CASES)
def test_numpy_model_matches_taurex3(baseline, models, observation, case):
    """The shared NumPy model reproduces the TauREx 3 reference."""
    model = models[case]

    native_grid, native_depth, native_transmission, _ = model.model()
    np.testing.assert_array_equal(native_grid, baseline["native_wngrid"])
    np.testing.assert_allclose(
        native_depth,
        baseline[f"{case}__native_spectrum"],
        rtol=SPECTRUM_TOLERANCE[case],
        atol=0.0,
    )
    expected = baseline[f"{case}__native_transmission"]
    if np.all(expected > 0.0):
        np.testing.assert_allclose(native_transmission, expected, rtol=1e-12, atol=0.0)

    observed_grid, depth, transmission, _ = model.model(
        wngrid=observation.wavenumberGrid
    )
    np.testing.assert_array_equal(observed_grid, baseline["obs_wngrid"])
    np.testing.assert_allclose(
        depth,
        baseline[f"{case}__obs_spectrum"],
        rtol=SPECTRUM_TOLERANCE[case],
        atol=0.0,
    )
    expected = baseline[f"{case}__obs_transmission"]
    if np.all(expected > 0.0):
        np.testing.assert_allclose(transmission, expected, rtol=1e-12, atol=0.0)

    binned = observation.create_binner().bin_model(
        model.model(wngrid=observation.wavenumberGrid)
    )[1]
    np.testing.assert_allclose(
        np.ravel(binned), baseline[f"{case}__binned"], rtol=1e-10, atol=0.0
    )


@pytest.mark.parametrize("case", CASES)
def test_jax_model_matches_taurex3(baseline, models, observation, case):
    """The differentiable model reproduces the TauREx 3 reference as well."""
    import jax.numpy as jnp

    from taurex.differentiability import Atmosphere

    model = models[case]
    atmosphere = Atmosphere(model, observation, fit_params=[])
    theta = jnp.zeros(0, dtype=jnp.float64)

    grid, depth = atmosphere.native_spectrum(theta)
    np.testing.assert_array_equal(np.asarray(grid), baseline["obs_wngrid"])
    np.testing.assert_allclose(
        np.asarray(depth),
        baseline[f"{case}__obs_spectrum"],
        rtol=SPECTRUM_TOLERANCE[case],
        atol=0.0,
    )

    depth, tau, _ = atmosphere.forward(theta)
    np.testing.assert_allclose(
        np.asarray(depth),
        baseline[f"{case}__obs_spectrum"],
        rtol=SPECTRUM_TOLERANCE[case],
        atol=0.0,
    )
    expected = baseline[f"{case}__obs_transmission"]
    # A saturated reference row has transmission zero, so its optical depth is
    # infinite; only the non-saturated cases can be compared in tau.
    if np.all(expected > 0.0):
        np.testing.assert_allclose(
            np.asarray(tau), -np.log(expected), rtol=1e-6, atol=1e-12
        )

    binned = atmosphere.spectrum(theta)
    np.testing.assert_allclose(
        np.asarray(binned), baseline[f"{case}__binned"], rtol=1e-10, atol=0.0
    )
