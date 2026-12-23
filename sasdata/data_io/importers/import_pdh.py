"""
Import Anton Paar SAXSess data (.pdh files).

A PDH file has five header lines, one line per data point (Q, I and the uncertainty in I), and then an XML ``fileinfo``
block describing the measurement::

    title
    keywords
    <number of points> and seven integers
    five numbers, the last of which is the wavelength (nm)
    five numbers
    Q I dI           (once for each point)
    <fileinfo version="3.50"> ... </fileinfo>

The header lines and XML are stored in the same places as the legacy ``anton_paar_saxs_reader``.
"""

import logging
import re
from pathlib import Path

import numpy as np
from lxml import etree

from sasdata.data import SasMeasurement
from sasdata.data_io.importer import Importer, Source_Type, is_text, read_header
from sasdata.data_util.loader_exceptions import FileContentsException
from sasdata.dataset_types import one_dim
from sasdata.metadata import Detector, Instrument, Metadata, MetaNode, Sample, Source
from sasdata.quantities import unit_parser, units
from sasdata.quantities.quantity import NamedQuantity, Quantity
from sasdata.quantities.units import Unit

logger = logging.getLogger(__name__)

INSTRUMENT_NAME = "Anton Paar SAXSess Instrument"
# Units of Q and I when the XML doesn't say
DEFAULT_Q_UNITS = "1/nm"
DEFAULT_I_UNITS = "1/um^2"
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _numbers(line: str, count: int, integers: bool = False) -> list[float] | None:
    """The numbers on a line, or None if the line isn't exactly ``count`` numbers."""
    tokens = line.split()
    if len(tokens) != count or not all(_NUMBER.match(t) for t in tokens):
        return None
    if integers and not all(re.match(r"^[+-]?\d+$", t) for t in tokens):
        return None
    return [float(t) for t in tokens]


def looks_like_pdh(lines: list[str]) -> bool:
    """The layout of the header: any title and keywords, 8 integers, 5 numbers, 5 numbers, then 3 numbers."""
    if len(lines) < 6:
        return False
    first = _numbers(lines[2], 8, integers=True)
    return (
        first is not None
        and first[0] > 0
        and _numbers(lines[3], 5) is not None
        and _numbers(lines[4], 5) is not None
        and _numbers(lines[5], 3) is not None
    )


def parse_pdh_unit(text: str | None, default: str | None = None) -> Unit | None:
    """
    Parse a unit as written in a PDH file. Prefixes are separated from the unit by an underscore (``n_m^-1`` is 1/nm),
    products use ``*`` and temperatures are given in degrees Celsius. Returns None if the unit isn't understood.
    """
    text = (text or default or "").strip()
    if text.lower() in ("", "none"):
        return units.none
    text = text.replace("_", "").replace("*", "")
    try:
        return unit_parser.parse(text)
    except Exception:
        logger.warning("Unrecognised unit in PDH file: %s", text)
        return None


def parse_pdh_quantity(value: float, unit_text: str | None) -> Quantity | None:
    """A quantity from a value and its PDH unit. Temperatures in Celsius are converted to Kelvin."""
    if unit_text is not None and unit_text.strip() in ("degC", "°C"):
        return Quantity(value + 273.15, units.kelvin)
    unit = parse_pdh_unit(unit_text)
    return None if unit is None else Quantity(value, unit)


def parse_fileinfo(text: str) -> tuple[dict[str, dict[str, str]], dict[str, str], str | None]:
    """
    Read the XML block. Returns the parameters (by key, each with name, value, stddev, unit and quantity), the unit of
    each column (by key) and the version of the format.
    """
    root = etree.fromstring(text.encode("utf-8"))
    parameters = {}
    for parameter in root.iter("parameter"):
        parameters[parameter.get("key")] = {v.get("key"): (v.text or "").strip() for v in parameter.iter("value")}
    columns = {}
    for column in root.iter("column"):
        for value in column.iter("value"):
            if value.get("key") == "unit":
                columns[column.get("key")] = (value.text or "").strip()
    return parameters, columns, root.get("version")


def parameter_quantity(parameters: dict[str, dict[str, str]], key: str) -> Quantity | None:
    parameter = parameters.get(key)
    if not parameter or "value" not in parameter:
        return None
    try:
        return parse_pdh_quantity(float(parameter["value"]), parameter.get("unit"))
    except ValueError:
        return None


def parse_pdh(text: str, name: str) -> SasMeasurement:
    lines = text.splitlines()
    if not looks_like_pdh(lines):
        raise FileContentsException("File does not have the layout of an Anton Paar SAXSess (PDH) file")

    title = lines[0].strip() or None
    keywords = lines[1].strip()
    points = int(_numbers(lines[2], 8)[0])
    header_wavelength = _numbers(lines[3], 5)[4]

    data = []
    for line in lines[5:5 + points]:
        row = _numbers(line, 3)
        if row is None:
            raise FileContentsException(f"Expected {points} lines of Q, I and dI but found: {line.strip()!r}")
        data.append(row)
    if len(data) != points:
        raise FileContentsException(f"The header gives {points} points but the file only has {len(data)}")
    array = np.asarray(data)

    parameters: dict[str, dict[str, str]] = {}
    columns: dict[str, str] = {}
    version = None
    xml_start = text.find("<fileinfo")
    if xml_start >= 0:
        try:
            parameters, columns, version = parse_fileinfo(text[xml_start:])
        except etree.XMLSyntaxError as e:
            logger.warning("The XML information at the end of %s could not be read: %s", name, e)

    q_units = parse_pdh_unit(columns.get("X"), DEFAULT_Q_UNITS) or unit_parser.parse(DEFAULT_Q_UNITS.replace("_", ""))
    i_units = parse_pdh_unit(columns.get("Y"), DEFAULT_I_UNITS) or unit_parser.parse(DEFAULT_I_UNITS.replace("_", ""))

    q = NamedQuantity(name="Q", value=array[:, 0], units=q_units)
    intensity = NamedQuantity(name="I", value=array[:, 1], units=i_units).with_standard_error(
        Quantity(array[:, 2], i_units)
    )

    wavelength = parameter_quantity(parameters, "Wavelength")
    if wavelength is None and header_wavelength:
        wavelength = Quantity(header_wavelength, units.nanometers)
    source = Source(
        radiation="x-ray", beam_shape=None, wavelength=wavelength, wavelength_min=None, wavelength_max=None,
        wavelength_spread=None, beam_size=None,
    )
    detector = Detector(
        name=None, distance=parameter_quantity(parameters, "SampleDetector"), offset=None, orientation=None,
        beam_center=None, pixel_size=None, slit_length=parameter_quantity(parameters, "CounterSlitLength"),
    )
    sample = Sample(
        name=title, sample_id=None, transmission=None, thickness=None,
        temperature=parameter_quantity(parameters, "Temperature"), position=None, orientation=None, details=[],
    )

    raw_nodes = [
        MetaNode(name="Instrument", attrs={}, contents=INSTRUMENT_NAME),
        MetaNode(name="Keywords", attrs={}, contents=keywords),
    ]
    if version:
        raw_nodes.append(MetaNode(name="FileInfoVersion", attrs={}, contents=version))
    for key, parameter in parameters.items():
        contents = None
        try:
            contents = parse_pdh_quantity(float(parameter["value"]), parameter.get("unit"))
        except (KeyError, ValueError):
            pass
        attrs = {k: v for k, v in parameter.items() if k not in ("name", "value")}
        raw_nodes.append(MetaNode(name=key, attrs=attrs, contents=contents if contents is not None
                                  else parameter.get("value", "")))

    metadata = Metadata(
        title=title, run=[], definition=None, process=[], sample=sample,
        instrument=Instrument(collimations=[], source=source, detector=[detector]),
        magnetic=None, raw=MetaNode(name=title or name, attrs={}, contents=raw_nodes),
    )
    return SasMeasurement(
        name=name, dataset_type=one_dim, data_contents={"Q": q, "I": intensity}, metadata=metadata, verbose=False
    )


class PdhImporter(Importer):
    """Importer for Anton Paar SAXSess (.pdh) files."""

    name = "Anton Paar SAXSess"
    priority = 40

    @classmethod
    def can_import(cls, source: Source_Type) -> bool:
        """Recognised from the layout of the header lines, not from the file extension."""
        header = read_header(source)
        if not is_text(header):
            return False
        lines = header.decode("utf-8", errors="replace").lstrip("﻿").splitlines()
        return looks_like_pdh(lines)

    def load_data(self, source: Source_Type) -> dict[str, SasMeasurement]:
        """Load a PDH file. It holds one measurement, keyed by the name of the file."""
        if isinstance(source, (str, Path)):
            with open(source, encoding="utf-8", errors="replace") as infile:
                text = infile.read()
            name = Path(source).stem
        else:
            contents = source.read()
            text = contents.decode("utf-8", errors="replace") if isinstance(contents, bytes) else contents
            name = Path(getattr(source, "name", "") or "pdh").stem
        text = text.lstrip("﻿")
        measurement = parse_pdh(text, name)
        return {measurement.name: measurement}
