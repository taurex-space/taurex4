"""Fixtures for the TauREx 3 reproduction tests.

The opacity tables, observation, and model cases come from the same module the
baseline generator uses, so the test and the reference run cannot drift apart.
"""

import pytest

from taurex.cache import GlobalCache
from taurex.cache import OpacityCache
from tests.fixtures.taurex3.generate_baseline import configure_caches
from tests.fixtures.taurex3.generate_baseline import make_observation
from tests.fixtures.taurex3.generate_baseline import model_cases
from tests.fixtures.taurex3.generate_baseline import write_synthetic_tables


@pytest.fixture
def data_path(tmp_path):
    """Write the synthetic tables and point the TauREx caches at them."""
    cache = GlobalCache()
    previous = {
        "mpi_use_shared": cache["mpi_use_shared"],
        "opacity_method": cache["opacity_method"],
        "xsec_path": cache["xsec_path"],
        "cia_path": cache["cia_path"],
    }

    write_synthetic_tables(tmp_path)
    configure_caches(tmp_path)

    yield tmp_path

    OpacityCache().clear_cache()
    for key, value in previous.items():
        cache[key] = value


@pytest.fixture
def observation():
    """The twenty-bin observation recorded in the baseline."""
    return make_observation()


@pytest.fixture
def models(data_path):
    """The model configurations recorded in the baseline."""
    return model_cases()
