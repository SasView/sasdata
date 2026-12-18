"""
Tests of the deprecation warnings on the legacy loaders, savers and data structures.
"""
import importlib
import inspect
import pkgutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import sasdata.dataloader
import sasdata.file_converter
from sasdata.deprecation import (
    DATA_URL,
    EXPORTER_URL,
    IMPORTER_URL,
    SasDataDeprecationWarning,
    deprecated_class,
    deprecated_function,
)

ASCII_FILE = Path(__file__).parent / "test_files" / "data" / "ascii_test_1.txt"


def legacy_modules():
    names = ["sasdata.data_util.registry"]
    for package in (sasdata.dataloader, sasdata.file_converter):
        names.append(package.__name__)
        names.extend(m.name for m in pkgutil.walk_packages(package.__path__, package.__name__ + "."))
    return [importlib.import_module(name) for name in names]


def public_members(module):
    """Classes and functions that are defined in (not just imported into) a module."""
    for name, member in vars(module).items():
        if name.startswith("_") or getattr(member, "__module__", None) != module.__name__:
            continue
        if inspect.isclass(member) and not issubclass(member, BaseException):
            yield name, member
        elif inspect.isfunction(member):
            yield name, member


def test_everything_in_the_legacy_modules_is_deprecated():
    """Guards against a new class or function being added to the legacy system without a warning."""
    missing = []
    for module in legacy_modules():
        for name, member in public_members(module):
            marked = "__sasdata_deprecated__" in (vars(member) if inspect.isclass(member) else member.__dict__)
            if not marked:
                missing.append(f"{module.__name__}.{name}")
    assert not missing


def test_importing_the_legacy_modules_does_not_warn():
    code = (
        "import warnings; warnings.simplefilter('error');"
        "import sasdata.dataloader.loader, sasdata.dataloader.data_info, sasdata.file_converter.cansas_writer, "
        "sasdata.file_converter.FileConverterUtilities, sasdata.data_util.registry"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_loader_warns_once_and_links_to_the_new_system():
    from sasdata.dataloader.loader import Loader

    with pytest.warns(SasDataDeprecationWarning) as record:
        data = Loader().load(str(ASCII_FILE))
    assert data
    assert len(record) == 1
    assert IMPORTER_URL in str(record[0].message)
    assert EXPORTER_URL in str(record[0].message)
    assert record[0].filename == __file__  # attributed to the caller, not to sasdata


def test_using_the_loaded_data_does_not_warn():
    from sasdata.dataloader.loader import Loader

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = Loader().load(str(ASCII_FILE))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data.clone_without_data()  # builds a new Data1D inside the legacy code
        data + data  # so does arithmetic


def test_data_structures_warn_and_link_to_the_new_ones():
    from sasdata.dataloader.data_info import Data1D

    with pytest.warns(SasDataDeprecationWarning, match="SasData") as record:
        Data1D(x=[1.0, 2.0], y=[1.0, 2.0])
    assert len(record) == 1
    assert DATA_URL in str(record[0].message)


def test_readers_warn_once_for_the_reader_and_name_the_importer():
    from sasdata.dataloader.readers.cansas_reader import Reader

    with pytest.warns(SasDataDeprecationWarning, match="XmlImporter") as record:
        Reader()
    assert len(record) == 1
    assert "CanSASXmlExporter" in str(record[0].message)


def test_savers_warn_and_name_the_exporter():
    from sasdata.file_converter.nxcansas_writer import NXcanSASWriter

    with pytest.warns(SasDataDeprecationWarning, match="NXcanSASExporter"):
        NXcanSASWriter()


def test_functions_without_a_replacement_say_so():
    from sasdata.file_converter.FileConverterUtilities import toFloat

    with pytest.warns(SasDataDeprecationWarning, match="no equivalent yet"):
        toFloat("1.5")


def test_subclass_of_a_deprecated_class_warns_where_it_is_created():
    from sasdata.dataloader.filereader import FileReader

    class MyReader(FileReader):
        pass

    with pytest.warns(SasDataDeprecationWarning) as record:
        MyReader()
    assert len(record) == 1
    assert record[0].filename == __file__


def test_decorators_keep_behaviour_and_extend_the_docstring():
    @deprecated_function("something.new", "https://example.org/new")
    def add(a, b):
        """Add."""
        return a + b

    @deprecated_class(None, None)
    class Thing:
        """A thing."""

        def __init__(self, value):
            self.value = value

    with pytest.warns(SasDataDeprecationWarning, match="something.new"):
        assert add(1, 2) == 3
    with pytest.warns(SasDataDeprecationWarning, match="no equivalent yet"):
        assert Thing(4).value == 4
    assert "Deprecated" in add.__doc__ and add.__doc__.startswith("Add.")
    assert "Deprecated" in Thing.__doc__
    assert add.__name__ == "add"
