"""
Export SESANS data to SES (version 1.0) files.

A SES file is a delimited text file with a header of ``key value`` lines, a ``BEGIN_DATA`` line, a line naming the
columns and then the data::

    FileFormatVersion       1.0
    DataFileTitle           ...
    Sample                  ...
    Thickness               0.2
    Thickness_unit          cm
    Theta_zmax              0.0168
    Theta_zmax_unit         rad
    Theta_ymax              0.0168
    Theta_ymax_unit         rad
    Orientation             Z
    SpinEchoLength_unit     Ang
    Depolarisation_unit     A-2 cm-1
    Wavelength_unit         Ang

    BEGIN_DATA
    SpinEchoLength Depolarisation Depolarisation_error Wavelength
    ...

Uncertainties are written as ``<name>_error`` columns. The files can be read by
:class:`sasdata.data_io.importers.import_sesans.SesansImporter` and by SasView, which needs the sample thickness, the
acceptance angles and the encoding orientation in the header, the same units for the spin echo length and the
wavelength, and a ``Depolarisation_error`` column.
"""

import numpy as np

from sasdata.data import SasMeasurement
from sasdata.data_io.exporter import ExportError
from sasdata.data_io.exporters.export_ascii import DelimitedTextExporter
from sasdata.dataset_types import sesans
from sasdata.metadata import Process
from sasdata.quantities import unit_parser
from sasdata.quantities.quantity import Quantity
from sasdata.quantities.units import NamedUnit, Unit

FILE_FORMAT_VERSION = "1.0"

# Columns written first, in this order, followed by any others in the data.
COLUMN_ORDER = ["SpinEchoLength", "Depolarisation", "Wavelength"]

# Conventional SESANS units for quantities whose units have no name of their own (e.g. A^-2 cm^-1 is stored as a
# derived unit). The data is converted to these units when they are equivalent to the units of the data.
CONVENTIONAL_UNITS = {
    "Depolarisation": "A-2 cm-1",
}

# Header keys written from the structured metadata, which are skipped when copying the rest of the raw header.
RESERVED_KEYS = {"FileFormatVersion", "DataFileTitle", "Title", "Sample", "Thickness", "Theta_zmax", "Theta_ymax",
                 "Orientation"}

# Symbols used to write units with no name of their own in SI units, keyed by dimension.
SI_SYMBOLS = {"length": "m", "time": "s", "mass": "kg", "temperature": "K", "angle_hint": "rad"}

# Width of the key column in the header, matching the files written by SESANS instruments.
KEY_WIDTH = 24


def unit_string(unit: Unit, column: str | None = None) -> tuple[str, float]:
    """
    A string for a unit that the SESANS importers can parse, and the factor to multiply values by to express them in
    that unit.

    :raises ExportError: If the unit has no name and cannot be written in a conventional or SI form.
    """
    if isinstance(unit, NamedUnit):
        return unit.ascii_symbol, 1.0
    conventional = CONVENTIONAL_UNITS.get(column)
    if conventional is not None:
        target = unit_parser.parse(conventional)
        if target.equivalent(unit):
            return conventional, unit.scale / target.scale
    dimensions = vars(unit.dimensions)
    if any(power for name, power in dimensions.items() if name not in SI_SYMBOLS):
        raise ExportError(f"Unable to write the units of {column or 'a value'} ({unit}) to a SES file.")
    parts = [f"{SI_SYMBOLS[name]}^{power}" if power != 1 else SI_SYMBOLS[name]
             for name, power in dimensions.items() if power]
    return (" ".join(parts) if parts else "none"), unit.scale


def find_sesans_process(datum: SasMeasurement) -> Process | None:
    """The process holding the SESANS acceptance angles and encoding orientation, as created by the importer."""
    for process in datum.metadata.process or []:
        if {"ymax", "zmax", "orientation"} <= set(process.terms or {}):
            return process
    return None


def single_line(value) -> str:
    """A header value on one line, keeping its other spacing."""
    return " ".join(line.strip() for line in str(value).splitlines()).strip()


class SesansExporter(DelimitedTextExporter):
    """Exporter for SESANS (.ses) files. Supports SESANS data, one dataset per file."""

    name = "SESANS"
    aliases = ("ses", "spin echo", "spin-echo SANS")
    extensions = (".ses",)
    supported_dataset_types = (sesans,)

    def validate_data(self, data: list[SasMeasurement]):
        """The SESANS importers need the sample thickness, acceptance angles and encoding orientation."""
        super().validate_data(data)
        for datum in data:
            sample = datum.metadata.sample
            if sample is None or sample.thickness is None:
                raise ExportError(f'"{datum.name}" has no sample thickness, which SES files must include.')
            if find_sesans_process(datum) is None:
                raise ExportError(f'"{datum.name}" has no SESANS acceptance angles (Theta_ymax and Theta_zmax) or '
                                  f'encoding orientation, which SES files must include.')

    def build_columns(self, datum: SasMeasurement) -> tuple[list[str], list[np.ndarray]]:
        """
        The column names, as they appear on the line after BEGIN_DATA, and their values. The units of each column are
        written in the header by :meth:`header_lines`, from :attr:`column_units`.
        """
        contents: dict[str, Quantity] = datum._data_contents
        names = [name for name in COLUMN_ORDER if name in contents] + \
                [name for name in contents if name not in COLUMN_ORDER]

        # SasView needs the spin echo length and wavelength in the same units.
        units_for: dict[str, Unit] = {name: contents[name].units for name in names}
        if "SpinEchoLength" in contents and "Wavelength" in contents and \
                contents["Wavelength"].units.equivalent(contents["SpinEchoLength"].units):
            units_for["Wavelength"] = contents["SpinEchoLength"].units

        headings: list[str] = []
        columns: list[np.ndarray] = []
        self.column_units: dict[str, str] = {}
        for name in names:
            quantity = contents[name]
            symbol, factor = unit_string(units_for[name], name)
            # Convert to the units being written: first to the chosen unit, then by the factor for its string.
            scale = quantity.units.scale / units_for[name].scale * factor
            self.column_units[name] = symbol
            headings.append(name)
            columns.append(np.asarray(quantity.value, dtype=float).reshape(-1) * scale)
            if quantity.has_error or name == "Depolarisation":
                # SasView requires a Depolarisation_error column, so it is written as zeros if there are no errors.
                error = quantity.standard_error.value if quantity.has_error else np.zeros_like(quantity.value)
                headings.append(f"{name}_error")
                columns.append(np.asarray(error, dtype=float).reshape(-1) * scale)
        return headings, columns

    def header_lines(self, datum: SasMeasurement, names: list[str]) -> list[str]:
        metadata = datum.metadata
        sample = metadata.sample
        terms = find_sesans_process(datum).terms
        title = metadata.title or datum.name

        entries: list[tuple[str, str]] = [
            ("FileFormatVersion", FILE_FORMAT_VERSION),
            ("DataFileTitle", title),
            # SasView requires the sample name; use the title if it is missing.
            ("Sample", sample.name or title),
        ]
        for key, quantity in [("Thickness", sample.thickness), ("Theta_zmax", terms["zmax"]),
                              ("Theta_ymax", terms["ymax"])]:
            symbol, factor = unit_string(quantity.units, key)
            entries.append((key, repr(float(np.ravel(quantity.value)[0]) * factor)))
            entries.append((f"{key}_unit", symbol))
        entries.append(("Orientation", str(terms["orientation"])))

        # Keep any other header values from the original file, such as the operator and date.
        written = set(RESERVED_KEYS) | {f"{key}_unit" for key in RESERVED_KEYS} | \
                  {f"{name}_unit" for name in self.column_units}
        raw = metadata.raw
        if raw is not None and isinstance(raw.contents, list):
            for node in raw.contents:
                if node.name in written or not isinstance(node.contents, str) or not node.contents.strip():
                    continue
                if not node.name or any(c.isspace() for c in node.name):
                    continue
                entries.append((node.name, node.contents))
                written.add(node.name)

        entries.extend((f"{name}_unit", symbol) for name, symbol in self.column_units.items())

        lines = [f"{key:<{KEY_WIDTH - 1}} {single_line(value)}" for key, value in entries if single_line(value)]
        lines += ["", "BEGIN_DATA", self.delimiter.join(names)]
        return lines
