.. data_export_help.rst

.. _Exporting_data:

Exporting data
==============

.. warning::
   `Loader().save()` and the writers in `sasdata.file_converter`, described under `Legacy saver (deprecated)`_, are
   deprecated and now raise a `SasDataDeprecationWarning`. They are replaced by the `Exporter` class in
   `sasdata/data_io/exporter.py <https://github.com/SasView/sasdata/blob/master/sasdata/data_io/exporter.py>`_ and its
   children in `sasdata/data_io/exporters <https://github.com/SasView/sasdata/tree/master/sasdata/data_io/exporters>`_.

Exporting to a file
-------------------

The `Exporter` class writes `SasMeasurement` objects, such as those returned by the :ref:`Importing_data` importers, to a
file. Each format is handled by a child exporter that writes files the matching importer, and SasView, can read back.

`Exporter.export()` writes a single file. The data can be one measurement, a list of measurements, or the dictionary
returned by `Importer.load()`. The format is chosen from the file extension unless an exporter is named. An
`ExportError` is raised if the data could not be exported.

.. code-block:: RST

    (sasdata) $ python
    >>> from sasdata.data_io.importer import Importer
    >>> from sasdata.data_io.exporter import Exporter
    >>> measurements = Importer.load("/path/to/imported/file.ext")
    >>> Exporter.export(measurements, "/path/to/exported/filename.h5")
    >>> Exporter.export(measurements, "/path/to/exported/no_extension", exporter="canSAS XML")

`Exporter().export_data()` writes several files at once. It takes a dictionary of destination file to data, and returns a
list of error messages, one for each file that could not be written. An empty list means everything was exported.

.. code-block:: RST

    >>> errors = Exporter().export_data({"out.h5": [data_1, data_2], "out.csv": data_1})

Both methods accept `overwrite=False` to refuse to replace an existing file.

Supported formats
-----------------

The exporter is selected by name (not case sensitive; aliases also work) or, if no exporter is named, from the file
extension. If neither identifies an exporter, an error lists the known exporters and extensions.

.. list-table:: Exporters
   :header-rows: 1

   * - Exporter
     - Aliases
     - Extensions
     - Data
     - Datasets per file
   * - `NXcanSASExporter` (`NXcanSAS`)
     - `NXcanSAS HDF5`, `HDF5`, `h5`, `nexus`
     - `.h5` (default), `.hdf5`, `.hdf`, `.nxs`
     - 1D, 2D, 3D
     - Any number
   * - `CanSASXmlExporter` (`canSAS XML`)
     - `cansas`, `xml`, `canSAS 1D XML`
     - `.xml`
     - 1D
     - Any number
   * - `AsciiExporter` (`ASCII`)
     - `text`, `multi-column ascii`, `txt`, `dat`
     - `.txt` (default), `.dat`, `.abs`
     - 1D, 2D, 3D
     - One
   * - `CsvExporter` (`CSV`)
     - `comma separated values`, `comma-separated values`
     - `.csv`
     - 1D
     - One

SESANS data cannot be exported yet. Please read more on the supported :ref:`formats`.

Units
-----

Units are never converted. Every quantity is written in the units it has in the data, and the units are recorded in the
file (in the column headings of text files and in the unit attributes of HDF5 and XML files), so the sasdata
importers read the data back unchanged. The one exception is canSAS XML, which holds a single unit for Q and its
resolution, so a separate `dQ` quantity is converted to the units of Q.

.. note::
   SasView's own loaders assume 1/Å and 1/cm for text files, do not convert the units of HDF5 files, and only convert
   the XML units they know (which do not include `nm^-1`). Data should already be in 1/Å and 1/cm to be read correctly
   by SasView.

SasView reads 1D text data from `.txt` and `.csv` files and 2D text data only from `.dat` files, so save 1D data as
`.txt` and 2D data as `.dat`.

Safety checks
-------------

Before anything is written, the exporter checks that the destination directory exists and can be written to, that the
destination is not a directory, and that the data can be held by the format (a supported dataset type, and only one
dataset for the text formats). The file is written to a temporary file in the destination directory and then moved
into place, so an existing file is never left half-written if an export fails.

Legacy saver (deprecated)
-------------------------

.. warning::
   Everything in this section is deprecated, will be removed in a future release, and raises a
   `SasDataDeprecationWarning` when used. It is kept here only to help with moving existing code to the `Exporter`.

The `Loader().save()` method accepts 3 arguments; `file`, which is the file path to save the file into, `data`, which is the
`Data1D` or `Data2D` object, and `format`, a file extension. If a format is passed to `save`, any file extension
in the file path will be superseded. If no file extension is given in the filename or format, a ValueError will be thrown.

Save `format` options are limited to:
  * `.xml`: for the canSAS XML format
  * `.h5`: for the NXcanSAS format
  * `.txt`: for the multi-column ascii format
  * `.csv`: for a comma delimited text format

.. list-table:: Save argument examples and associated data output
   :header-rows: 1

   * - filename
     - format
     - saved file name
     - saved file format
   * - 'mydata'
     - '.csv'
     - mydata.csv
     - CSV format
   * - 'mydata.xml'
     - None
     - mydata.xml
     - canSAS XML format
   * - 'mydata.xml'
     - '.csv'
     - mydata.xml.csv
     - CSV format
   * - 'mydata'
     - None
     - N/A
     - raises `ValueError`

.. code-block:: RST

    (sasdata) $ python
    >>> from sasdata.dataloader.loader import Loader
    >>> loader_module = Loader()
    >>> loaded_data_sets = loader_module.load("/path/to/imported/file.ext")
    >>> loaded_data_set = loaded_data_sets[0]
    >>> loader_module.save('/path/to/file/exported/filename.ext', loaded_data_set, '.ext')

To move to the new system, replace `Loader().save(path, data, format)` with `Exporter.export(data, path, exporter=...)`.
The legacy
`Data1D <../../dev/generated/sasdata.dataloader.html#sasdata.dataloader.data_info.Data1D>`_ and
`Data2D <../../dev/generated/sasdata.dataloader.html#sasdata.dataloader.data_info.Data2D>`_ documentation is still
available.

.. ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ

.. note::  This help document was last modified by Jeff Krzywon, 18Dec2026.
