"""Generate the TauREx 3 reference spectra used by the reproduction tests.

Run this script in a Python environment with TauREx 3 installed, not the
TauREx 4 checkout::

    python -m venv .venv-taurex3
    . .venv-taurex3/bin/activate
    pip install "taurex==3.4.0"
    python tests/fixtures/taurex3/generate_baseline.py

The model, synthetic opacity tables, and observation mirror
``tests/differentiability/conftest.py``. Keeping the generator next to the
fixture makes it possible to see exactly what the baseline contains and to
regenerate it when the reference model changes.

The resulting ``transmission_baseline.npz`` is committed so the normal test
suite only needs TauREx 4.
"""

import argparse
import json
import pickle  # noqa: S403
import sys
import tempfile
from pathlib import Path

import numpy as np


TAUREX3_VERSION_PREFIX = "3."

WAVENUMBER_GRID = np.linspace(2200.0, 2600.0, 120)
TEMPERATURE_GRID = np.linspace(300.0, 1500.0, 6)
# The interpolation code expects the pressure axis to increase. A descending
# axis makes this synthetic table produce sign-changing cross-sections, which
# would turn the optical depth negative in the reference run.
PRESSURE_GRID = np.logspace(0.0, 6.0, 5)


def cross_sections() -> np.ndarray:
    """Temperature and pressure dependent cross-sections in cm^2."""
    temperature = TEMPERATURE_GRID[None, :, None]
    pressure = PRESSURE_GRID[:, None, None]
    wavenumber = WAVENUMBER_GRID[None, None, :]

    band = np.exp(-(((wavenumber - 2350.0) / 60.0) ** 2))
    scale = 1e-18 * band + 1e-21
    return scale * (1.0 + 500.0 / temperature) * (1.0 + 1e-6 * pressure)


def write_synthetic_tables(directory: Path) -> None:
    """Write the opacity and CIA tables the tests share."""
    import h5py

    opacity_file = directory / "1H2-16O__synth.R1000_2-5mu.xsec.TauREx.h5"
    with h5py.File(opacity_file, "w") as handle:
        handle.create_dataset("bin_edges", data=WAVENUMBER_GRID)
        handle.create_dataset("t", data=TEMPERATURE_GRID)
        pressure = handle.create_dataset("p", data=PRESSURE_GRID)
        pressure.attrs["units"] = "Pa"
        handle.create_dataset("xsecarr", data=cross_sections())
        handle.create_dataset("mol_name", data=np.array([b"H2O"]))

    cia_table = (
        np.outer(
            1.0 + 200.0 / TEMPERATURE_GRID,
            np.exp(-(((WAVENUMBER_GRID - 2400.0) / 150.0) ** 2)),
        )
        * 1e-40
    )
    with open(directory / "H2-H2.db", "wb") as handle:
        pickle.dump(
            {
                "t": TEMPERATURE_GRID,
                "wno": WAVENUMBER_GRID,
                "xsecarr": cia_table,
                "name": "H2-H2",
            },
            handle,
        )


def configure_caches(directory: Path) -> None:
    """Point the TauREx caches at the synthetic tables."""
    from taurex.cache import CIACache
    from taurex.cache import GlobalCache
    from taurex.cache import OpacityCache

    GlobalCache()["mpi_use_shared"] = False
    GlobalCache()["opacity_method"] = "xsec"
    OpacityCache().clear_cache()
    OpacityCache().set_opacity_path(str(directory))
    CIACache().set_cia_path(str(directory))


def make_model(
    temperature_profile=None,
    h2o_mix_ratio: float = 1e-4,
    cia: bool = True,
    flat_mie: bool = True,
):
    """Build the synthetic transmission model used by the baseline."""
    from taurex.contributions import AbsorptionContribution
    from taurex.contributions import CIAContribution
    from taurex.contributions import FlatMieContribution
    from taurex.contributions import RayleighContribution
    from taurex.data import Planet
    from taurex.data.profiles.chemistry import ConstantGas
    from taurex.data.profiles.chemistry import TaurexChemistry
    from taurex.data.profiles.pressure import SimplePressureProfile
    from taurex.data.profiles.temperature import Isothermal
    from taurex.data.stellar import BlackbodyStar
    from taurex.model import TransmissionModel

    chemistry = TaurexChemistry(fill_gases=["H2", "He"], ratio=0.172)
    chemistry.addGas(ConstantGas("H2O", mix_ratio=h2o_mix_ratio))

    if temperature_profile is None:
        temperature_profile = Isothermal(T=900.0)

    model = TransmissionModel(
        planet=Planet(planet_mass=0.74, planet_radius=1.38),
        star=BlackbodyStar(temperature=6000.0, radius=1.16),
        pressure_profile=SimplePressureProfile(
            nlayers=30, atm_min_pressure=1e-2, atm_max_pressure=1e6
        ),
        temperature_profile=temperature_profile,
        chemistry=chemistry,
    )
    model.add_contribution(AbsorptionContribution())
    model.add_contribution(RayleighContribution())
    if cia:
        model.add_contribution(CIAContribution(cia_pairs=["H2-H2"]))
    if flat_mie:
        model.add_contribution(
            FlatMieContribution(flat_mix_ratio=1e-24, flat_topP=1e2, flat_bottomP=-1)
        )
    model.model()
    return model


def make_observation():
    """The twenty-bin observation the tests use."""
    from taurex.data.spectrum import ArraySpectrum

    wavelength = np.linspace(4.0, 4.5, 20)
    data = np.full(wavelength.shape, 0.015)
    error = np.full(wavelength.shape, 1e-4)
    width = np.full(wavelength.shape, 0.02)
    return ArraySpectrum(np.vstack([wavelength, data, error, width]).T)


def model_cases():
    """The model configurations recorded in the baseline."""
    from taurex.data.profiles.temperature import NPoint

    return {
        "default": make_model(),
        "absorbing": make_model(h2o_mix_ratio=1e-12, cia=False, flat_mie=False),
        "thin": make_model(h2o_mix_ratio=1e-30, cia=False, flat_mie=False),
        "npoint": make_model(
            temperature_profile=NPoint(
                T_surface=1200.0,
                T_top=500.0,
                temperature_points=[900.0],
                pressure_points=[1e2],
                smoothing_window=10,
            )
        ),
    }


def main() -> None:
    """Write the baseline archive."""
    import taurex

    if not taurex.__version__.startswith(TAUREX3_VERSION_PREFIX):
        raise SystemExit(
            f"This script must run with TauREx 3, found {taurex.__version__}. "
            "Create a separate environment and install taurex==3.4.0."
        )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("transmission_baseline.npz"),
        help="Where to write the baseline archive",
    )
    args = parser.parse_args()

    observation = make_observation()
    payload = {
        "taurex_version": np.array(taurex.__version__),
        "numpy_version": np.array(np.__version__),
        "obs_wavelength": observation.wavelengthGrid,
        "obs_spectrum": observation.spectrum,
        "obs_error": observation.errorBar,
    }
    payload["model_params"] = np.array(
        json.dumps(
            {
                "default": {},
                "absorbing": {
                    "h2o_mix_ratio": 1e-12,
                    "cia": False,
                    "flat_mie": False,
                },
                "thin": {"h2o_mix_ratio": 1e-30, "cia": False, "flat_mie": False},
                "npoint": {
                    "T_surface": 1200.0,
                    "T_top": 500.0,
                    "temperature_points": [900.0],
                    "pressure_points": [1e2],
                    "smoothing_window": 10,
                },
            },
            sort_keys=True,
        )
    )

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        write_synthetic_tables(directory)
        configure_caches(directory)

        cases = model_cases()
        payload["case_names"] = np.array(list(cases))

        native_grid = None
        observation_grid = None
        for name, model in cases.items():
            _, native_spectrum, native_transmission, _ = model.model()
            _, observation_spectrum, observation_transmission, _ = model.model(
                wngrid=observation.wavenumberGrid
            )
            binned = observation.create_binner().bin_model(
                model.model(wngrid=observation.wavenumberGrid)
            )[1]

            if native_grid is None:
                native_grid = np.asarray(model.nativeWavenumberGrid)
                observation_grid = np.asarray(
                    model.model(wngrid=observation.wavenumberGrid)[0]
                )
            else:
                np.testing.assert_array_equal(
                    native_grid, np.asarray(model.nativeWavenumberGrid)
                )

            payload[f"{name}__native_spectrum"] = np.asarray(native_spectrum)
            payload[f"{name}__native_transmission"] = np.asarray(native_transmission)
            payload[f"{name}__obs_spectrum"] = np.asarray(observation_spectrum)
            payload[f"{name}__obs_transmission"] = np.asarray(observation_transmission)
            payload[f"{name}__binned"] = np.ravel(np.asarray(binned))

        payload["native_wngrid"] = native_grid
        payload["obs_wngrid"] = observation_grid

    np.savez_compressed(args.output, **payload)
    print(f"Wrote {args.output} with TauREx {taurex.__version__}")


if __name__ == "__main__":
    sys.exit(main())
