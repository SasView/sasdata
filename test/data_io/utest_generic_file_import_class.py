"""
    Unit tests for the generic file reader class
"""

import logging
import os
import unittest

import numpy as np
import pytest

from sasdata.data_io.importer import Importer
from sasdata.data_io.importers import AsciiImporter, HDF5Importer, PdhImporter, SesansImporter, XmlImporter
from sasdata.dataloader.data_info import Data1D, DataInfo, plottable_1D
from sasdata.dataloader.filereader import FileReader
from sasdata.dataloader.loader import Loader
from test import local_data_finder

logger = logging.getLogger(__name__)


def find(filename):
    return local_data_finder(filename)


class GenericFileReaderTests(unittest.TestCase):

    def setUp(self):
        self.reader = MockFileReader()
        self.bad_file = find("ACB123.txt")
        self.good_file = find("123ABC.txt")
        self.generic_reader = Loader()
        self.deprecated_file_type = find("FEB18012.ASC")

    def test_bad_file_path(self):
        self.assertRaises(FileNotFoundError, self.reader.read,
                          self.bad_file)

    def test_good_file_path(self):
        f = open(self.good_file, 'w')
        f.write('123ABC exists!')
        f.close()
        output = self.reader.read(self.good_file)
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0].meta_data["blah"], '123ABC exists!')

    def test_old_file_types(self):
        f = self.generic_reader.load(self.deprecated_file_type)
        last_f = f[0]
        if hasattr(last_f, "errors"):
            self.assertEqual(len(last_f.errors), 1)
        else:
            self.fail("Errors did not propogate to the file properly.")

    def test_same_file_unknown_extensions(self):
        # Five files, all with the same content, but different file extensions
        no_ext = find("TestExtensions")
        not_xml = find("TestExtensions.notxml")
        # Deprecated extensions
        asc_dep = find("TestExtensions.asc")
        nxs_dep = find("TestExtensions.nxs")
        # Native extension as a baseline
        xml_native = find("TestExtensions.xml")
        # Load the files and check contents
        no_ext_load = self.generic_reader.load(no_ext)
        asc_load = self.generic_reader.load(asc_dep)
        nxs_load = self.generic_reader.load(nxs_dep)
        not_xml_load = self.generic_reader.load(not_xml)
        xml_load = self.generic_reader.load(xml_native)
        self.check_unknown_extension(no_ext_load[0])
        self.check_unknown_extension(asc_load[0])
        self.check_unknown_extension(nxs_load[0])
        self.check_unknown_extension(not_xml_load[0])
        self.check_unknown_extension(xml_load[0])
        # Be sure the deprecation warning is passed with the file
        self.assertEqual(len(asc_load[0].errors), 1)
        self.assertEqual(len(nxs_load[0].errors), 0)

    def test_caller_method(self):
        xml_native = find("TestExtensions.xml")
        f_load = self.generic_reader.load(xml_native)[0]
        f_call = Loader()([xml_native])[0]
        self.assertEqual(str(f_call), str(f_load))

    def check_unknown_extension(self, data):
        self.assertTrue(isinstance(data, Data1D))
        self.assertEqual(len(data.x), 138)
        self.assertEqual(data.sample.ID, "TK49 c10_SANS")
        self.assertEqual(data.meta_data["loader"], "CanSAS XML 1D")

    def tearDown(self):
        if os.path.isfile(self.bad_file):
            os.remove(self.bad_file)
        if os.path.isfile(self.good_file):
            os.remove(self.good_file)

class MockFileReader(FileReader):
    def get_file_contents(self):
        """
        Reader specific class to access the contents of the file
        All reader classes that inherit from FileReader must implement
        """
        x = np.zeros(0)
        y = np.zeros(0)
        self.current_dataset = plottable_1D(x,y)
        self.current_datainfo = DataInfo()
        self.current_datainfo.meta_data["blah"] = self.nextline()
        self.send_to_output()


class TestImporterClass:
    def test_basic_import(self):
        file_list = [
            find("TestExtensions.xml"),
            find("FEB18012.ASC"),
            find("Anton-Paar.pdh"),
            find("ascii_test_1.txt"),
            find("MAR07232_rest.h5"),
            find("nans_in_2d_data.DAT")
        ]
        importer = Importer()
        imported_data, errors = importer.import_data(file_list)
        assert len(imported_data) == 6
        assert imported_data[0].name == "TK49 c10_SANS"
        assert imported_data[4].name == "MAR07232_rest_out.dat"
        assert errors == []

    def test_missing_file(self):
        missing = find("ACB123.txt")
        imported_data, errors = Importer().import_data([missing, find("TestExtensions.xml")])
        assert len(imported_data) == 1
        assert len(errors) == 1
        assert "File does not exist" in errors[0]

    @pytest.mark.parametrize("filename, expected_importer", [
        ("TestExtensions.xml", XmlImporter),
        ("FEB18012.ASC", AsciiImporter),
        ("Anton-Paar.pdh", PdhImporter),
        ("ascii_test_1.txt", AsciiImporter),
        ("MAR07232_rest.h5", HDF5Importer),
        ("nans_in_2d_data.DAT", AsciiImporter),
        ("ACB123.txt", None),
    ])
    def test_find_importer(self, filename, expected_importer):
        assert Importer.find_importer(find(filename)) is expected_importer

    @pytest.mark.parametrize("filename", [
        "TestExtensions", "TestExtensions.asc", "TestExtensions.nxs", "TestExtensions.notxml", "TestExtensions.xml",
    ])
    def test_file_type_inferred_from_contents(self, filename):
        """The file extension should not matter: the importer is chosen from the file contents"""
        assert Importer.find_importer(find(filename)) is XmlImporter
        data = Importer.load(find(filename))
        assert list(data.keys()) == ["TK49 c10_SANS"]
        measurement = data["TK49 c10_SANS"]
        assert len(measurement.ordinate.value) == 138
        assert measurement.metadata.sample.sample_id == "TK49 c10_SANS"

    def test_registry(self):
        importers = Importer.importers()
        for importer in (HDF5Importer, XmlImporter, SesansImporter, AsciiImporter):
            assert importer in importers
            assert issubclass(importer, Importer)
        # Check priorities are in proper order and the Ascii Importer is always a last resort
        priorities = [importer.priority for importer in importers]
        assert all(x < y for x, y in zip(priorities, priorities[1:]))
        assert importers[-1] is AsciiImporter

    def test_unknown_file_type(self):
        with pytest.raises(ValueError):
            Importer().load_data(find("ACB123.txt"))
