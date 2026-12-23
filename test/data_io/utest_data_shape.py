"""
Data with more than one dimension is stored flat, with the shape it had in its source kept in the data object. These
tests check that the data is flattened, that the shape can be restored, and that nothing is lost or reordered.
"""

from pathlib import Path

import numpy as np
import pytest

from sasdata.data import SasMeasurement
from sasdata.data_io.exporter import Exporter
from sasdata.data_io.importer import Importer
from sasdata.dataset_types import one_dim, three_dim, two_dim
from sasdata.quantities import units
from sasdata.quantities.quantity import NamedQuantity, Quantity

EXAMPLES = Path(__file__).parent.parent.parent / "sasdata" / "example_data"


def grid_2d(rows: int = 7, columns: int = 5, errors: bool = True) -> dict[str, NamedQuantity]:
    """Every value is different, so any change of order is noticed. Index [i, j] holds a number that says where it is."""
    row, column = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    qx = 0.01 * (column + 1) - 0.1
    qy = 0.02 * (row + 1) - 0.1
    intensity = 100.0 * row + column
    contents = {
        "Qx": NamedQuantity("Qx", qx, units.per_angstrom),
        "Qy": NamedQuantity("Qy", qy, units.per_angstrom),
        "I": NamedQuantity("I", intensity, units.per_centimeter, standard_error=intensity / 10 + 0.5 if errors else None),
        "mask": NamedQuantity("mask", (row + column) % 2 == 0, units.none),
    }
    return contents


def test_2d_data_is_flattened_and_remembers_its_shape():
    data = SasMeasurement("grid", grid_2d(), two_dim)
    assert data.shape == (7, 5)
    assert data.is_flattened
    for key in ["Qx", "Qy", "I", "mask"]:
        assert data[key].value.shape == (35,)
    assert data["I"].standard_error.value.shape == (35,)


def test_flattening_is_row_major():
    original = grid_2d()
    data = SasMeasurement("grid", original, two_dim)
    assert np.array_equal(data["I"].value, original["I"].value.reshape(-1))
    # The point at row 3, column 2 is at 3 * 5 + 2
    assert data["I"].value[3 * 5 + 2] == 302.0


@pytest.mark.parametrize("key", ["Qx", "Qy", "I", "mask"])
def test_native_shape_is_restored_exactly(key):
    original = grid_2d()
    data = SasMeasurement("grid", original, two_dim)
    restored = data.in_native_shape(key)
    assert restored.value.shape == (7, 5)
    assert np.array_equal(restored.value, original[key].value)
    assert restored.units == original[key].units
    assert restored.name == original[key].name


def test_uncertainties_are_restored_with_the_values():
    original = grid_2d()
    data = SasMeasurement("grid", original, two_dim)
    restored = data.in_native_shape("I")
    assert restored.has_error
    assert np.array_equal(restored.standard_error.value, original["I"].standard_error.value)
    assert not data.in_native_shape("Qx").has_error


def test_native_contents_has_every_quantity():
    original = grid_2d()
    data = SasMeasurement("grid", original, two_dim)
    contents = data.native_contents()
    assert set(contents) == set(original)
    for key, quantity in contents.items():
        assert np.array_equal(quantity.value, original[key].value)


def test_restoring_shares_memory_with_the_flat_data():
    """Restoring the shape is a view, so it is cheap for large detectors. Quantities shouldn't be edited in place."""
    data = SasMeasurement("grid", grid_2d(), two_dim)
    assert np.shares_memory(data.in_native_shape("I").value, data["I"].value)


def test_already_flat_2d_data_is_unchanged():
    """Lists of points (e.g. from an ASCII file) have no grid shape to restore"""
    flat = {key: Quantity(q.value.reshape(-1), q.units) for key, q in grid_2d(errors=False).items()}
    data = SasMeasurement("points", flat, two_dim)
    assert data.shape == (35,)
    assert not data.is_flattened
    assert np.array_equal(data.in_native_shape("I").value, flat["I"].value)


def test_3d_data():
    shape = (4, 3, 2)
    values = np.arange(24.0).reshape(shape)
    contents = {
        "Qx": NamedQuantity("Qx", values + 0.1, units.per_angstrom),
        "Qy": NamedQuantity("Qy", values + 0.2, units.per_angstrom),
        "Qz": NamedQuantity("Qz", values + 0.3, units.per_angstrom),
        "I": NamedQuantity("I", values, units.per_centimeter, standard_error=values / 100),
    }
    data = SasMeasurement("volume", contents, three_dim)
    assert data.shape == shape
    assert data["I"].value.shape == (24,)
    assert np.array_equal(data["I"].value, np.arange(24.0))
    restored = data.in_native_shape("I")
    assert restored.value.shape == shape
    assert np.array_equal(restored.value, values)
    assert np.array_equal(restored.standard_error.value, values / 100)
    assert data.in_native_shape("Qz").value[3, 2, 1] == 23.3


def test_1d_data_is_not_changed():
    q = np.linspace(0.01, 0.5, 20)
    contents = {"Q": NamedQuantity("Q", q, units.per_angstrom), "I": NamedQuantity("I", q**-2, units.per_centimeter)}
    data = SasMeasurement("line", contents, one_dim)
    assert data.shape == (20,)
    assert not data.is_flattened
    assert data["I"] is contents["I"]
    assert data.in_native_shape("Q") is contents["Q"]


def test_quantities_of_another_shape_are_left_alone():
    contents = grid_2d()
    contents["dQx"] = NamedQuantity("dQx", np.float64(0.001), units.per_angstrom)
    data = SasMeasurement("grid", contents, two_dim)
    assert data["dQx"] is contents["dQx"]
    assert data.in_native_shape("dQx") is contents["dQx"]


def test_abscissae_and_ordinate_use_the_flat_data():
    data = SasMeasurement("grid", grid_2d(), two_dim)
    assert data.ordinate.value.shape == (35,)
    assert [axis.value.shape for axis in data.abscissae.axes] == [(35,), (35,)]


# ----------------------------------------------------------------------------------------------------------------------
# Loading files
# ----------------------------------------------------------------------------------------------------------------------


def test_bam_2d_file_is_flat_with_the_detector_shape():
    (data,) = Importer.load(EXAMPLES / "2d_data" / "BAM_2D.h5").values()
    assert data.shape == (1065, 1030)
    size = 1065 * 1030
    for key in ["I", "Qx", "Qy", "mask"]:
        assert data[key].value.shape == (size,)
    restored = data.in_native_shape("I")
    assert restored.value.shape == (1065, 1030)
    assert restored.has_error and restored.standard_error.value.shape == (1065, 1030)
    # Qx changes along the rows of the detector
    assert np.array_equal(data.in_native_shape("Qx").value.reshape(-1), data["Qx"].value)


@pytest.mark.parametrize("name", ["33837rear_2D_1.75_16.5_NXcanSAS_v3.h5", "14250_2D_NoDetInfo_NXcanSAS_v3.h5"])
def test_other_2d_files_have_the_same_layout(name):
    (data,) = Importer.load(EXAMPLES / "2d_data" / name).values()
    assert data.is_flattened
    size = int(np.prod(data.shape))
    assert all(data[key].value.shape == (size,) for key in ["I", "Qx", "Qy"])
    assert data.in_native_shape("I").value.shape == data.shape


def test_1d_file_is_unchanged():
    (data,) = Importer.load(EXAMPLES / "1d_data" / "FK403_0006_Nika.hdf").values()
    assert not data.is_flattened
    assert data["I"].value.ndim == 1


def test_2d_data_exports_with_its_shape(tmp_path):
    """The detector shape is written to NXcanSAS files as the shape of the datasets"""
    h5py = pytest.importorskip("h5py")
    original = SasMeasurement("grid", grid_2d(), two_dim)
    destination = tmp_path / "grid.h5"
    Exporter.export(original, destination)
    with h5py.File(destination, "r") as f:
        group = f["sasentry01"]["sasdata01"]
        assert group["I"].shape == (7, 5)
        assert np.array_equal(group["I"][()], original.in_native_shape("I").value)
    (loaded,) = Importer.load(destination).values()
    assert loaded.shape == (7, 5)
    assert np.array_equal(loaded["I"].value, original["I"].value)


def test_contents_that_are_not_quantities_are_kept_as_they_are():
    """SasMeasurement.from_json gives the contents as dictionaries, which can't be flattened"""
    contents = {"Q": {"value": [0.1, 0.2], "units": "1/A"}, "I": {"value": [1.0, 2.0], "units": "1/cm"}}
    data = SasMeasurement("json", contents, one_dim)
    assert data["Q"] is contents["Q"]
    assert not data.is_flattened
    data_2d = SasMeasurement("json", {"Qx": {}, "Qy": {}, "I": {}}, two_dim)
    assert data_2d["I"] == {}
    assert data_2d.in_native_shape("I") == {}
