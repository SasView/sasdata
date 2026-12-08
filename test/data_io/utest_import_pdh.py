"""Tests for the Anton Paar SAXSess (.pdh) importer"""

import io
from pathlib import Path

import pytest

from sasdata.data_io.importer import Importer
from sasdata.data_io.importers.import_pdh import PdhImporter
from sasdata.data_util.loader_exceptions import FileContentsException
from sasdata.quantities import units
from test import local_data_finder


@pytest.mark.parametrize("name", ["Anton-Paar.pdh", "10wtAOT_Reline_120_reduced.pdh", "saxess_example.pdh"])
def test_detected_without_extension(name):
    contents = Path(local_data_finder(name)).read_bytes()
    assert Importer.find_importer(io.BytesIO(contents)) is PdhImporter


def test_data_and_units():
    (measurement,) = Importer.load(local_data_finder("10wtAOT_Reline_120_reduced.pdh")).values()
    q, i = measurement._data_contents["Q"], measurement._data_contents["I"]
    assert len(q.value) == len(i.value) == 748
    assert q.units == units.per_nanometer
    assert i.units == units.per_square_micrometer
    assert i.value[0] == pytest.approx(7.477405e5, rel=1e-6)
    assert i.standard_error.value[0] == pytest.approx(3.255599e6, rel=1e-6)


def test_metadata():
    (measurement,) = Importer.load(local_data_finder("10wtAOT_Reline_120_reduced.pdh")).values()
    metadata = measurement.metadata
    assert metadata.title == "Reline 120 30C 2h background"
    assert metadata.instrument.source.radiation == "x-ray"
    assert metadata.instrument.source.wavelength.in_units_of(units.nanometers) == pytest.approx(0.1542)
    assert metadata.instrument.detector[0].distance.in_units_of(units.millimeters) == pytest.approx(261.2)
    assert metadata.instrument.detector[0].slit_length.in_units_of(units.per_nanometer) == pytest.approx(5.639055)
    assert metadata.sample.temperature.in_units_of(units.kelvin) == pytest.approx(303.15)
    names = [node.name for node in metadata.raw.contents]
    assert "Keywords" in names and "Instrument" in names and "Concentration" in names


def test_missing_title_is_none():
    (measurement,) = Importer.load(local_data_finder("Anton-Paar.pdh")).values()
    assert measurement.metadata.title is None


def test_truncated_data_is_rejected():
    lines = (Path(local_data_finder("Anton-Paar.pdh"))).read_text().splitlines()
    text = "\n".join(lines[:100])
    with pytest.raises(FileContentsException):
        PdhImporter().load_data(io.StringIO(text))


def test_other_text_is_not_pdh():
    assert not PdhImporter.can_import(io.BytesIO(b"Q I dI\n0.1 1.0 0.1\n0.2 0.9 0.1\n"))
