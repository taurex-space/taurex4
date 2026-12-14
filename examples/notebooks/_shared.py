"""Shared functions for example notebooks."""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np


EXOMOL_URLS = {
    "H2O": (
        "https://exomol.com/db/H2O/1H2-16O/POKAZATEL/"
        "1H2-16O__POKAZATEL__R15000_0.3-50mu.xsec.TauREx.h5"
    ),
    "CO2": (
        "https://exomol.com/db/CO2/12C-16O2/UCL-4000/"
        "12C-16O2__UCL-4000.R15000_0.3-50mu.xsec.TauREx.h5"
    ),
    "CH4": (
        "https://exomol.com/db/CH4/12C-1H4/MM/"
        "12C-1H4__MM.R15000_0.3-50mu.xsec.TauREx.h5"
    ),
    "NH3": (
        "https://exomol.com/db/NH3/14N-1H3/CoYuTe/"
        "14N-1H3__CoYuTe.R15000_0.3-50mu.xsec.TauREx.h5"
    ),
}

CIA_URLS = {
    "H2-H2_eq_2018.cia": ("https://hitran.org/data/CIA/alternate/H2-H2_eq_2018.cia"),
    "H2-He_eq_2011.cia": ("https://hitran.org/data/CIA/alternate/H2-He_eq_2011.cia"),
}


def find_project_root(start_path: Path | None = None) -> Path:
    """Find the project root directory."""
    current = start_path or Path.cwd()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() and (
            candidate / "src" / "taurex"
        ).exists():
            return candidate
    raise FileNotFoundError("Could not locate the TauREx project root.")


PROJECT_ROOT = find_project_root()
SRC_DIR = PROJECT_ROOT / "src"
TMP_DIR = PROJECT_ROOT / "examples" / "tmp"
XSEC_DIR = TMP_DIR / "xsec"
CIA_DIR = TMP_DIR / "cia"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

XSEC_DIR.mkdir(parents=True, exist_ok=True)
CIA_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path) -> Path:
    """Download a file from a URL."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    urlretrieve(url, destination)  # noqa: S310
    return destination


def ensure_opacity_data(download: bool = False) -> None:
    """Ensure opacity data is available."""
    required_xsec = [XSEC_DIR / url.rsplit("/", 1)[-1] for url in EXOMOL_URLS.values()]
    required_cia = [CIA_DIR / filename for filename in CIA_URLS]

    if download:
        for url in EXOMOL_URLS.values():
            download_file(url, XSEC_DIR / url.rsplit("/", 1)[-1])
        for filename, url in CIA_URLS.items():
            download_file(url, CIA_DIR / filename)

    missing = [path for path in [*required_xsec, *required_cia] if not path.exists()]
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Missing opacity data. Run ensure_opacity_data(download=True) first:\n"
            + missing_list
        )

    from taurex.cache import CIACache
    from taurex.cache import OpacityCache

    OpacityCache().set_opacity_path(str(XSEC_DIR))
    CIACache().set_cia_path(str(CIA_DIR))


def build_base_components(
    download: bool = False, nlayers: int = 100
) -> dict[str, object]:
    """Build base components for the model."""
    ensure_opacity_data(download=download)

    from taurex.chemistry import ConstantGas
    from taurex.chemistry import TaurexChemistry
    from taurex.planet import Planet
    from taurex.pressure import SimplePressureProfile
    from taurex.stellar import BlackbodyStar
    from taurex.temperature import Isothermal

    iso_t = Isothermal(T=2000.0)
    press = SimplePressureProfile(
        nlayers=nlayers, atm_min_pressure=1e-5, atm_max_pressure=1e5
    )
    chemistry = TaurexChemistry(fill_gases=["H2", "He"], ratio=0.1756)
    chemistry.addGas(ConstantGas(molecule_name="H2O", mix_ratio=1e-3))
    chemistry.addGas(ConstantGas(molecule_name="CH4", mix_ratio=1e-4))
    chemistry.addGas(ConstantGas(molecule_name="NH3", mix_ratio=1e-4))
    chemistry.addGas(ConstantGas(molecule_name="CO2", mix_ratio=1e-4))
    planet = Planet(planet_mass=0.74, planet_radius=1.38)
    star = BlackbodyStar(temperature=6117, radius=1.16)

    press.compute_pressure_profile()
    iso_t.initialize_profile(
        planet=planet,
        nlayers=press.nLayers,
        pressure_profile=press.profile,
    )
    chemistry.set_star_planet(star=star, planet=planet)
    chemistry.initialize_chemistry(
        nlayers=press.nLayers,
        temperature_profile=iso_t.profile,
        pressure_profile=press.profile,
    )

    return {
        "iso_t": iso_t,
        "press": press,
        "chemistry": chemistry,
        "planet": planet,
        "star": star,
    }


def build_transmission_model(
    include_cia: bool = False,
    include_rayleigh: bool = False,
    clouds=None,
    download: bool = False,
    nlayers: int = 100,
) -> dict[str, object]:
    """Build a transmission model."""
    from taurex.contributions import AbsorptionContribution
    from taurex.contributions import CIAContribution
    from taurex.contributions import RayleighContribution
    from taurex.model import TransmissionModel

    context = build_base_components(download=download, nlayers=nlayers)
    model = TransmissionModel(
        planet=context["planet"],
        temperature_profile=context["iso_t"],
        chemistry=context["chemistry"],
        star=context["star"],
        pressure_profile=context["press"],
    )
    model.add_contribution(AbsorptionContribution())
    if include_cia:
        model.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
    if include_rayleigh:
        model.add_contribution(RayleighContribution())
    if clouds is not None:
        model.add_contribution(clouds)
    model.build()
    return {**context, "tm": model}


def build_emission_model(
    temperature_profile=None,
    include_cia: bool = True,
    include_rayleigh: bool = True,
    download: bool = False,
    nlayers: int = 100,
) -> dict[str, object]:
    """Build an emission model."""
    from taurex.contributions import AbsorptionContribution
    from taurex.contributions import CIAContribution
    from taurex.contributions import RayleighContribution
    from taurex.model import EmissionModel

    context = build_base_components(download=download, nlayers=nlayers)
    selected_temperature = temperature_profile or context["iso_t"]
    selected_temperature.initialize_profile(
        planet=context["planet"],
        nlayers=context["press"].nLayers,
        pressure_profile=context["press"].profile,
    )
    context["chemistry"].initialize_chemistry(
        nlayers=context["press"].nLayers,
        temperature_profile=selected_temperature.profile,
        pressure_profile=context["press"].profile,
    )
    model = EmissionModel(
        planet=context["planet"],
        temperature_profile=selected_temperature,
        chemistry=context["chemistry"],
        star=context["star"],
        pressure_profile=context["press"],
    )
    model.add_contribution(AbsorptionContribution())
    if include_cia:
        model.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
    if include_rayleigh:
        model.add_contribution(RayleighContribution())
    model.build()
    return {**context, "em": model}


def build_differentiable_model(
    nlayers: int = 30,
    temperature: float = 950.0,
    planet_radius: float = 1.05,
    h2o_mix_ratio: float = 1e-3,
    include_cia: bool = True,
    include_rayleigh: bool = True,
    download: bool = False,
) -> dict[str, object]:
    """Build a small transmission model for the differentiable notebooks.

    Only water vapour is included, which keeps the JAX tracing and compilation
    times short while still exercising absorption, Rayleigh scattering and CIA.

    Parameters
    ----------
    nlayers:
        Number of atmospheric layers.

    temperature:
        Isothermal temperature in kelvin.

    planet_radius:
        Planet radius in Jupiter radii.

    h2o_mix_ratio:
        Constant water mixing ratio.

    include_cia:
        Whether to add H2-H2 and H2-He collision induced absorption.

    include_rayleigh:
        Whether to add Rayleigh scattering.

    download:
        Download the ExoMol and HITRAN example data if it is missing.

    Returns
    -------
    dict:
        The model under ``"tm"`` and the components that built it.

    """
    ensure_opacity_data(download=download)

    from taurex.chemistry import ConstantGas
    from taurex.chemistry import TaurexChemistry
    from taurex.contributions import AbsorptionContribution
    from taurex.contributions import CIAContribution
    from taurex.contributions import RayleighContribution
    from taurex.model import TransmissionModel
    from taurex.planet import Planet
    from taurex.pressure import SimplePressureProfile
    from taurex.stellar import BlackbodyStar
    from taurex.temperature import Isothermal

    pressure = SimplePressureProfile(
        nlayers=nlayers, atm_min_pressure=1e-4, atm_max_pressure=1e5
    )
    temperature_profile = Isothermal(T=temperature)
    chemistry = TaurexChemistry(fill_gases=["H2", "He"], ratio=0.1756)
    chemistry.addGas(ConstantGas("H2O", mix_ratio=h2o_mix_ratio))
    planet = Planet(planet_mass=0.74, planet_radius=planet_radius)
    star = BlackbodyStar(temperature=6117, radius=1.16)

    model = TransmissionModel(
        planet=planet,
        temperature_profile=temperature_profile,
        chemistry=chemistry,
        star=star,
        pressure_profile=pressure,
    )
    model.add_contribution(AbsorptionContribution())
    if include_rayleigh:
        model.add_contribution(RayleighContribution())
    if include_cia:
        model.add_contribution(CIAContribution(cia_pairs=["H2-H2", "H2-He"]))
    model.build()
    model.initialize_profiles()

    return {
        "tm": model,
        "planet": planet,
        "star": star,
        "iso_t": temperature_profile,
        "press": pressure,
        "chemistry": chemistry,
    }


def build_synthetic_observation(
    model,
    wavelength: np.ndarray | None = None,
    noise_level: float = 3e-5,
    seed: int = 42,
):
    """Generate a synthetic observation with the observation's own binner.

    The data are generated through ``observation.create_binner()``, which is
    the same binner the optimizer and the differentiable atmosphere use. This
    matters when comparing the NumPy and JAX spectra: generating the data with a
    different binner introduces a percent-level mismatch even though the
    underlying model is identical.

    Parameters
    ----------
    model:
        The forward model, evaluated at its current parameters.

    wavelength:
        Observation wavelengths in microns. A 1.1-2.2 micron grid with 18 bins
        is used by default.

    noise_level:
        Gaussian noise standard deviation added to the binned spectrum.

    seed:
        Seed for the noise realisation.

    Returns
    -------
    observation, clean_spectrum:
        The :class:`~taurex.data.spectrum.array.ArraySpectrum` and the noiseless
        binned spectrum it was generated from.

    """
    from taurex.data.spectrum.array import ArraySpectrum

    if wavelength is None:
        wavelength = np.logspace(np.log10(1.1), np.log10(2.2), 18)

    initial = np.column_stack(
        [
            wavelength,
            np.full_like(wavelength, 0.015),
            np.full_like(wavelength, noise_level),
        ]
    )
    observation = ArraySpectrum(spectrum=initial)
    binner = observation.create_binner()
    _, clean, _, _ = binner.bin_model(model.model(wngrid=observation.wavenumberGrid))
    clean = np.ravel(clean)
    rng = np.random.default_rng(seed)
    observation._obs_spectrum[:, 1] = clean + rng.normal(0.0, noise_level, clean.shape)
    return observation, clean
