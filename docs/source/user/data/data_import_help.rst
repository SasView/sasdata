.. data_import_help.rst

.. _Importing_data:

Importing data
==============

.. warning::
   The `Loader` class, the readers in `sasdata.dataloader` and the `Data1D`/`Data2D` data structures described under
   `Legacy loader (deprecated)`_ are deprecated and now raise a `SasDataDeprecationWarning`. They are replaced by the
   `Importer` class in
   `sasdata/data_io/importer.py <https://github.com/SasView/sasdata/blob/master/sasdata/data_io/importer.py>`_, which
   identifies the file format from its contents and returns `SasMeasurement` objects
   (`sasdata/data.py <https://github.com/SasView/sasdata/blob/master/sasdata/data.py>`_).

Importing a file
----------------

The `Importer` class loads any supported file without being told its format. Each importer recognises its own files
from their *contents*, never from the file extension, so files with a missing or wrong extension are read correctly.

`Importer.load()` loads a single file. It returns a dictionary of the measurements found in the file. The keys are names
that are unique within the file, and each value is a `SasMeasurement`.

.. code-block:: RST

    (sasdata) $ python
    >>> from sasdata.data_io.importer import Importer
    >>> measurements = Importer.load("/path/to/file.ext")  # dict[str, SasMeasurement]
    >>> measurement = next(iter(measurements.values()))  # The first measurement

The source can be a string or a `Path`. A `ValueError` is raised if the type of the file cannot be determined.

Importing several files
-----------------------

`Importer().import_data()` loads a list of files. Problems with one file do not stop the others from loading. It returns
all of the measurements loaded, as a list, together with a list of error messages for anything that could not be loaded
(missing files, unrecognised formats, and files that failed to load).

.. code-block:: RST

    >>> from sasdata.data_io.importer import Importer
    >>> measurements, errors = Importer().import_data(["a.h5", "b.ses", "c.txt"])
    >>> for error in errors:
    ...     print(error)

Supported formats
-----------------

Importers are tested in order of priority (lowest first) and the first one that recognises the file is used. Child
importers register themselves automatically, so a new importer only needs to subclass `Importer`, implement
`can_import()` and `load_data()`, and set `priority`.

.. list-table:: Importers
   :header-rows: 1

   * - Importer
     - Priority
     - Format, as recognised from the file contents
   * - `HDF5Importer`
     - 10
     - NXcanSAS HDF5 files
   * - `XmlImporter`
     - 20
     - canSAS XML (the `SASroot` namespace on the root element)
   * - `SesansImporter`
     - 30
     - SESANS files (`FileFormatVersion` on the first line)
   * - `PdhImporter`
     - 40
     - Anton Paar SAXSess `.pdh` files
   * - `AsciiImporter`
     - 1000
     - Any text file. This is the fallback used when no other importer recognises the file.

Please read more on the supported :ref:`formats`. The importers are in
`sasdata/data_io/importers <https://github.com/SasView/sasdata/tree/master/sasdata/data_io/importers>`_.

ASCII files
-----------

The `AsciiImporter` reads column-based text files. By default the columns, their units, the starting line and the
separators are guessed from the file. If the file has a heading line before the data naming each column and its
units, such as `Q(nm^-1) I(cm^-1) dI(cm^-1) dQ(nm^-1)` (as written by the :ref:`Exporting_data` exporters), those names
and units are used as they are, with no unit conversion.

To control how files are read, pass an `AsciiReaderParams` object, like those produced by the ASCII Reader Dialog in
SasView. When parameters are given, `load_data()` with no source loads every file listed in them.

.. code-block:: RST

    >>> from sasdata.data_io.importers.import_ascii import AsciiImporter, guess_params_from_filename
    >>> from sasdata.dataset_types import one_dim
    >>> params = guess_params_from_filename("/path/to/file.txt", one_dim)
    >>> measurements = AsciiImporter(params=params).load_data()

The `AsciiImporter` can only read files from a path.

Notes on the data returned
--------------------------

* Importers return a dictionary, even for files that hold a single measurement. SESANS files are returned as
  `{"Sesans": measurement}`.
* Anything that went wrong while reading a file is reported in the list of errors returned by `import_data()`.
* Quantities keep the units found in the file.

For more information on the data structure, please see the documentation for
`SasData and SasMeasurement <../../dev/generated/sasdata.data.html>`_ and for the
`metadata <../../dev/generated/sasdata.metadata.html>`_ stored with each measurement.

Legacy loader (deprecated)
--------------------------

.. warning::
   Everything in this section is deprecated, will be removed in a future release, and raises a
   `SasDataDeprecationWarning` when used. It is kept here only to help with moving existing code to the `Importer`.

The `Loader()` class is directly callable so a transient call can be made to the class or, for cases where repeated calls
are necessary, the `Loader()` instance can be assigned to a python variable.

The `Loader.load()` method accepts a string or list of strings to load a single or multiple data sets simultaneously. The
paths passed to `load()` can be any combination of `Path` objects, file path like string representations, or URIs. A list of `Data1D/Data2D`
objects is returned. An optional `format` parameter can be passed to specify the expected file extension associated with
a reader. If format is passed, it must either be a single value, or a list of values of the same length as the file path list.

.. code-block:: RST

    (sasdata) $ python
    >>> from sasdata.dataloader.loader import Loader
    >>> loaded_data_sets = Loader().load("/path/to/file.ext") # A list of Data objects
    >>> loaded_data_set = loaded_data_sets[0] # The first data object

To move to the new system, replace `Loader().load(path)` with `Importer.load(path)` (or `Importer().import_data(paths)`
for several files), and `Data1D`/`Data2D` with `SasMeasurement`. The legacy
`Data1D <../../dev/generated/sasdata.dataloader.html#sasdata.dataloader.data_info.Data1D>`_ and
`Data2D <../../dev/generated/sasdata.dataloader.html#sasdata.dataloader.data_info.Data2D>`_ documentation is still
available. The DANSE and TIFF readers have no equivalent importer yet.

.. ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ

.. note::  This help document was last modified by Jeff Krzywon, 18Dec2026.
