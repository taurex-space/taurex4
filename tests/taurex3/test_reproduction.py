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

# The reference was generated with one NumPy version; CI's Python 3.10
# resolves another, and platforms use different math libraries. That moves the
# saturated spectra by up to ~2e-10 relative, so 1e-7 leaves headroom while
# still catching any change to the model.
SPECTRUM_RTOL = 1e-7
# Grids and the observation arrays are plain coordinate transforms.
GRID_RTOL = 1e-12
# The optical depth is a log of a transmission that can approach one.
TAU_RTOL = 1e-5
TAU_ATOL = 1e-9


@pytest.fixture(scope="module")
def baseline():
    """Load the committed TauREx 3 reference arrays."""
    with np.load(BASELINE_PATH, allow_pickle=False) as data:
        yield {key: data[key] for key in data.files}


def test_baseline_was_generated_with_taurex3(baseline, observation):
    """The reference archive records the implementation that produced it."""
    assert baseline["taurex_version"].item() == "3.4.0"
    assert tuple(str(name) for name in baseline["case_names"]) == CASES
    np.testing.assert_allclose(
        observation.wavelengthGrid,
        baseline["obs_wavelength"],
        rtol=GRID_RTOL,
        atol=0.0,
    )
    np.testing.assert_allclose(
        observation.spectrum,
        baseline["obs_spectrum"],
        rtol=GRID_RTOL,
        atol=0.0,
    )
    np.testing.assert_allclose(
        observation.errorBar,
        baseline["obs_error"],
        rtol=GRID_RTOL,
        atol=0.0,
    )


@pytest.mark.parametrize("case", CASES)
def test_numpy_model_matches_taurex3(baseline, models, observation, case):
    """The shared NumPy model reproduces the TauREx 3 reference."""
    model = models[case]

    native_grid, native_depth, native_transmission, _ = model.model()
    np.testing.assert_allclose(
        native_grid, baseline["native_wngrid"], rtol=GRID_RTOL, atol=0.0
    )
    np.testing.assert_allclose(
        native_depth,
        baseline[f"{case}__native_spectrum"],
        rtol=SPECTRUM_RTOL,
        atol=0.0,
    )
    expected = baseline[f"{case}__native_transmission"]
    if np.all(expected > 0.0):
        np.testing.assert_allclose(
            native_transmission, expected, rtol=SPECTRUM_RTOL, atol=0.0
        )

    observed_grid, depth, transmission, _ = model.model(
        wngrid=observation.wavenumberGrid
    )
    np.testing.assert_allclose(
        observed_grid, baseline["obs_wngrid"], rtol=GRID_RTOL, atol=0.0
    )
    np.testing.assert_allclose(
        depth,
        baseline[f"{case}__obs_spectrum"],
        rtol=SPECTRUM_RTOL,
        atol=0.0,
    )
    expected = baseline[f"{case}__obs_transmission"]
    if np.all(expected > 0.0):
        np.testing.assert_allclose(transmission, expected, rtol=SPECTRUM_RTOL, atol=0.0)

    binned = observation.create_binner().bin_model(
        model.model(wngrid=observation.wavenumberGrid)
    )[1]
    np.testing.assert_allclose(
        np.ravel(binned),
        baseline[f"{case}__binned"],
        rtol=SPECTRUM_RTOL,
        atol=0.0,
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
    np.testing.assert_allclose(
        np.asarray(grid), baseline["obs_wngrid"], rtol=GRID_RTOL, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(depth),
        baseline[f"{case}__obs_spectrum"],
        rtol=SPECTRUM_RTOL,
        atol=0.0,
    )

    depth, tau, _ = atmosphere.forward(theta)
    np.testing.assert_allclose(
        np.asarray(depth),
        baseline[f"{case}__obs_spectrum"],
        rtol=SPECTRUM_RTOL,
        atol=0.0,
    )
    expected = baseline[f"{case}__obs_transmission"]
    # A saturated reference row has transmission zero, so its optical depth is
    # infinite; only the non-saturated cases can be compared in tau.
    if np.all(expected > 0.0):
        np.testing.assert_allclose(
            np.asarray(tau),
            -np.log(expected),
            rtol=TAU_RTOL,
            atol=TAU_ATOL,
        )

    binned = atmosphere.spectrum(theta)
    np.testing.assert_allclose(
        np.asarray(binned),
        baseline[f"{case}__binned"],
        rtol=SPECTRUM_RTOL,
        atol=0.0,
    )
