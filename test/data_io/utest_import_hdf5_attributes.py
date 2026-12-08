"""Tests that the HDF5 importer names data using the attributes of the NXcanSAS data group"""

from pathlib import Path

import numpy as np
import pytest

from sasdata.data_io.importer import Importer
from sasdata.data_io.importers.import_hdf5 import attribute_names, component_axis
from sasdata.quantities import units

EXAMPLES = Path(__file__).parent.parent.parent / "sasdata" / "example_data"


@pytest.mark.parametrize(
    "value, expected",
    [("Q", ["Q"]), ("Q,Q", ["Q", "Q"]), (b"Q", ["Q"]), (np.array([b"Q", b"Q"]), ["Q", "Q"]), (None, [])],
)
def test_attribute_names(value, expected):
    assert attribute_names(value) == expected


def test_component_axis():
    assert component_axis((3, 10, 12), (10, 12)) == 0
    assert component_axis((10, 3, 12), (10, 12)) == 1
    assert component_axis((10, 12), (10, 12)) is None


def test_bam_2d_loads_with_qx_qy():
    (measurement,) = Importer.load(EXAMPLES / "2d_data" / "BAM_2D.h5").values()
    assert measurement.dataset_type.name == "2D I vs Q"
    contents = measurement._data_contents
    assert {"I", "Qx", "Qy", "mask"} <= set(contents)
    assert "Q" not in contents
    assert contents["I"].value.shape == contents["Qx"].value.shape == contents["Qy"].value.shape
    assert contents["I"].has_error
    assert contents["Qx"].units == units.per_angstrom
    assert contents["mask"].units == units.none
    # Qx and Qy are the first two components of Q, in that order
    assert np.min(contents["Qx"].value) == pytest.approx(-0.107, abs=1e-3)
    assert np.min(contents["Qy"].value) == pytest.approx(-0.134, abs=1e-3)


def test_nika_loads_with_pixel_units():
    (measurement,) = Importer.load(EXAMPLES / "1d_data" / "FK403_0006_Nika.hdf").values()
    assert measurement.dataset_type.name == "1D I vs Q"
    assert {"Q", "I", "dQ"} <= set(measurement._data_contents)


@pytest.mark.parametrize("name", ["33837rear_2D_1.75_16.5_NXcanSAS_v3.h5", "14250_2D_NoDetInfo_NXcanSAS_v3.h5"])
def test_existing_2d_files_unchanged(name):
    (measurement,) = Importer.load(EXAMPLES / "2d_data" / name).values()
    assert {"I", "Qx", "Qy"} <= set(measurement._data_contents)
