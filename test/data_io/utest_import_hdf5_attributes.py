"""Tests that the HDF5 importer names data using the attributes of the NXcanSAS data group"""

from pathlib import Path

import numpy as np
import pytest

from sasdata.data_io.importer import Importer
from sasdata.data_io.importers.import_hdf5 import attribute_names, component_axis
from sasdata.quantities import units
from test import local_data_finder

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


# IP8.h5 and IP9.h5 hold the same data. IP8 stores its strings with a variable length (h5py reads them as str) and IP9
# stores them with a fixed length (h5py reads them as bytes), including the attributes that say how the file is laid out.
STRING_FILES = ["IP8.h5", "IP9.h5"]


def raw_summary(node):
    """Everything in the raw metadata as plain values, so that two trees can be compared"""
    if isinstance(node.contents, list):
        contents = [raw_summary(child) for child in node.contents]
    elif hasattr(node.contents, "units"):
        contents = repr((np.asarray(node.contents.value).tolist(), str(node.contents.units)))
    else:
        # repr, because NaN != NaN
        contents = repr(np.asarray(node.contents).tolist())
    return node.name, sorted((k, repr(np.asarray(v).tolist())) for k, v in node.attrs.items()), contents


@pytest.mark.parametrize("name", STRING_FILES)
def test_string_storage_files_load(name):
    (measurement,) = Importer.load(local_data_finder(name)).values()
    assert measurement.dataset_type.name == "1D I vs Q"
    assert {"Q", "I", "dQ"} <= set(measurement._data_contents)
    assert measurement._data_contents["I"].has_error
    assert measurement._data_contents["Q"].units == units.per_angstrom
    assert measurement._data_contents["I"].units == units.per_centimeter


def test_string_storage_files_are_identical():
    (variable,) = Importer.load(local_data_finder("IP8.h5")).values()
    (fixed,) = Importer.load(local_data_finder("IP9.h5")).values()
    assert set(variable._data_contents) == set(fixed._data_contents)
    for key, quantity in variable._data_contents.items():
        other = fixed._data_contents[key]
        assert np.array_equal(quantity.value, other.value)
        assert quantity.units == other.units
        assert quantity.has_error == other.has_error
        if quantity.has_error:
            assert np.array_equal(quantity.standard_error.value, other.standard_error.value)
    assert variable.metadata.title == fixed.metadata.title


def test_decode_attribute():
    from sasdata.data_io.importers.import_hdf5 import decode_attribute

    assert decode_attribute(np.bytes_(b"Q")) == "Q"
    assert decode_attribute("Q") == "Q"
    assert list(decode_attribute(np.array([b"Q", b"Q"]))) == ["Q", "Q"]
    assert decode_attribute(3) == 3
