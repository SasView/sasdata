# Sasdata

A package for importing and exporting reduced small angle scattering data.

The data importers and exporters provided are usable as a standalone package, or in conjunction with the sasview analysis package.

# Citing and Acknowledging SasData

If you found this software useful to your work please cite and/or acknowledge its use in your publications.
The latest instructions for citing and acknowledging are available on our website.

[Citing SasData](http://www.sasview.org/cite/#citing-sasdata)
[Acknowledging SasData](http://www.sasview.org/cite/#acknowledging-sasview)

## Install
The easiest way to use sasdata is by using [SasView](http://www.sasview.org).

View the latest release on the [sasdata pypi page](https://pypi.org/project/sasdata/) and install using `pip install sasdata`.

To run sasdata from the source, create a python environment using python 3.12 or higher and install all dependencies
 - Using a [python virtual environment](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/)::

       $ python -m venv sasdata
       $ .\sasdata\Scripts\activate (Windows) -or- source sasdata/bin/activate (Mac/Linux)
       (sasdata) $ python -m pip install -e .
 
 - Using any [anaconda](https://www.anaconda.com/) distribution::
   
       $ conda create -n sasdata
       $ conda activate sasdata
       (sasdata) $ python -m pip install -e .

If you are wanting to work on the development of `sasdata`, then the packages to run
unit tests and build documentation can be installed with::

      $ python -m pip install -r requirements-dev.txt

## Data Formats

> **Deprecation notice:** the `Loader` class, the readers in `sasdata.dataloader`, the writers and loaders in
> `sasdata.file_converter` and the `Data1D`/`Data2D` data structures are deprecated and raise a
> `SasDataDeprecationWarning`. Each warning names its replacement and links to it. They are replaced by the
> [`Importer`](https://github.com/SasView/sasdata/blob/master/sasdata/data_io/importer.py) and
> [`Exporter`](https://github.com/SasView/sasdata/blob/master/sasdata/data_io/exporter.py) classes, which load and save
> [`SasMeasurement`](https://github.com/SasView/sasdata/blob/master/sasdata/data.py) objects with their
> [metadata](https://github.com/SasView/sasdata/blob/master/sasdata/metadata.py). See [Legacy loader](#legacy-loader-deprecated)
> for the old usage.

### Importing

`Importer.load()` loads a single file and returns a dictionary of the measurements it contains, keyed by a name that is
unique within the file. The file format is identified from the file *contents*, never from the file extension, so
files with a missing or misleading extension are read correctly.

`Importer().import_data()` loads a list of files, and returns the measurements together with a list of error messages for
any file that could not be loaded. Quantities keep the units found in the file.

- Supported import formats, in the order they are tried:
  - [NXcanSAS](https://manual.nexusformat.org/classes/applications/NXcanSAS.html) HDF5 (`.h5`, `.hdf`, `.hdf5`, `.nxs`): `HDF5Importer`
  - [canSAS XML](https://www.cansas.org/formats/canSAS1d/1.1/doc/index.html) (`.xml`): `XmlImporter`
  - [Multi-column SESANS](https://www.sasview.org/docs/user/qtgui/MainWindow/data_formats_help.html#d-sesans-format) data (`.ses`, `.sesans`): `SesansImporter`
  - Anton Paar reduced SAXS format (`.pdh`): `PdhImporter`
  - Multi-column ASCII (`.txt`, `.csv`, `.dat`, `.abs`, ...): `AsciiImporter`, the fallback for any text file. Column names and
    units are guessed, or read from a heading line such as `Q(nm^-1) I(cm^-1) dI(cm^-1) dQ(nm^-1)`.
    An `AsciiReaderParams` object, like those made by the ASCII Reader Dialog in SasView, controls how files are read.
- Not yet available in the new system: DANSE, TIFF image, and BSL/OTOKO loading.

### Exporting

`Exporter.export()` writes data (one measurement, a list of them, or the dictionary returned by `Importer.load()`) to a
file, and raises an `ExportError` if that fails. `Exporter().export_data()` writes several files at once and returns a
list of error messages. The exporter is chosen from the file extension, or by passing `exporter="name"`.

- Supported export formats:

| Exporter            | Name (aliases)                        | Extensions                          | Data       | Datasets per file |
|---------------------|---------------------------------------|-------------------------------------|------------|-------------------|
| `NXcanSASExporter`  | `NXcanSAS` (`HDF5`, `h5`, `nexus`)    | `.h5`, `.hdf5`, `.hdf`, `.nxs`      | 1D, 2D, 3D | Any number        |
| `CanSASXmlExporter` | `canSAS XML` (`cansas`, `xml`)        | `.xml`                              | 1D         | Any number        |
| `AsciiExporter`     | `ASCII` (`text`, `txt`, `dat`)        | `.txt`, `.dat`, `.abs`              | 1D, 2D, 3D | One               |
| `CsvExporter`       | `CSV`                                 | `.csv`                              | 1D         | One               |

Units are never converted: each quantity is written in the units it has in the data, and the units are recorded in the
file. SasView's own loaders assume 1/Å and 1/cm for text files, so data should already be in those units to be read
correctly by SasView. SESANS data cannot be exported yet.

More information on the recognized data formats is available on the
[sasview website](https://www.sasview.org/docs/user/qtgui/MainWindow/data_formats_help.html).

### Legacy loader (deprecated)

The `Loader` class is deprecated and will be removed in a future release. It is described here only to help with moving
existing code to the `Importer` and `Exporter`.

The `Loader.load()` method accepts a string or list of strings and returns a list of `Data1D/Data2D` objects. An optional
`format` parameter specifies the expected file extension associated with a reader. The `save()` method accepts the file path
to save to, a `Data1D` or `Data2D` object, and a file extension. If an extension is passed to `save`, any extension in the
file path is superseded. If no extension is given in the filename or format, a ValueError is thrown.

- Legacy load `format` options: `.xml`, `.h5`/`.hdf`/`.hdf5`/`.nxs`, `.txt`, `.csv`, `.ses`/`.sesans`, `.dat` (2D NIST), `.abs`/`.cor` (1D NIST), `.pdh`
- Legacy save `format` options: `.xml`, `.h5`, `.txt`, `.csv`

| filename     | format | saved file name | saved file format |
|--------------|--------|-----------------|-------------------|
| 'mydata'     | '.csv' | mydata.csv      | CSV format        |
| 'mydata.xml' | None   | mydata.xml      | canSAS XML format |
| 'mydata.xml' | '.csv' | mydata.xml.csv  | CSV format        |
| 'mydata'     | None   | -               | raise ValueError  |

## Example Data

A number of data files are included with this package available in `sasdata.example_data`.

- Each subdirectory has a specific type of data.
  - `1d_data`: 1-dimensional SAS data. A few examples are `apoferritin.txt` which is SANS from apoferritin, 3 files starting with `AOT_` that are contrast variations for a mircroemulsion, and `latex_smeared.xml` with SANS and USANS data for spherical latex particles.
  - `2d_data`: 2-dimensional SAS data. Examples include 3 `P123_....dat` files for a polymer concentration series.
  - `convertible_files`: A series of data sets that can be converted via the (deprecated) data conversion tool in the `sasdata.file_converter` package.
  - `dls_data`: *NOTE* Not loadable by sasdata. Two example DLS data sets that will be loadable in a future release.
  - `image_data`: Image file loadable only from the (deprecated) `sasdata.dataloader.readers.tiff_reader`. The files are all the same image, but in different image formats.
  - `sesans_data`: SESANS data sets. `sphere_isis.ses` is spin-echo SANS from a sample with spherical particles.
- To directly access this data via a python prompt, `import data_path from sasdata` returns the absolute path to `sasdata.example_data`

## Usage

### Accessing example data

    (sasdata) $ python
    >>> from sasdata import data_path
    >>> from sasdata.data_io.importer import Importer
    >>> measurements = Importer.load(data_path / '1d_data' / 'apoferritin.txt')

### Importing and exporting data sets

    (sasdata) $ python
    >>> from sasdata.data_io.importer import Importer
    >>> from sasdata.data_io.exporter import Exporter
    >>> measurements = Importer.load("/path/to/file.ext")  # dict[str, SasMeasurement]
    >>> measurement = next(iter(measurements.values()))  # The first measurement
    >>> Exporter.export(measurements, "/path/to/new/file.h5")  # Format chosen from the extension

### Importing several files and handling errors

    (sasdata) $ python
    >>> from sasdata.data_io.importer import Importer
    >>> from sasdata.data_io.exporter import Exporter
    >>> measurements, errors = Importer().import_data(["a.h5", "b.xml", "c.txt"])
    >>> errors = Exporter().export_data({"out.csv": measurements[0], "out.xml": measurements[:2]})

### Legacy usage (deprecated)

Each of these calls raises a `SasDataDeprecationWarning` that links to the replacement classes.

    (sasdata) $ python
    >>> from sasdata.dataloader.loader import Loader
    >>> loaded_data_sets = Loader().load("/path/to/file.ext")
    >>> Loader().save('/path/to/new/file.ext', loaded_data_sets[0], format=None)
