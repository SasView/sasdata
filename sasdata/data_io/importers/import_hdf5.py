import logging
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
from h5py import Dataset as HDF5Dataset
from h5py import Group as HDF5Group

from sasdata.data import SasMeasurement
from sasdata.data_backing import Dataset as SASDataDataset
from sasdata.data_backing import Group as SASDataGroup
from sasdata.data_io.importer import SNIFF_SIZE, Importer, Source_Type, Value_Type, read_header
from sasdata.dataset_types import one_dim, three_dim, two_dim
from sasdata.metadata import (
    Aperture,
    BeamSize,
    Collimation,
    Detector,
    Instrument,
    Metadata,
    MetaNode,
    Process,
    Rot3,
    Sample,
    Source,
    Vec3,
)
from sasdata.quantities import units
from sasdata.quantities.quantity import NamedQuantity, Quantity
from sasdata.quantities.unit_parser import parse

# test_file = "../../../sasdata/example_data/1d_data/33837rear_1D_1.75_16.5_NXcanSAS_v3.h5"
# test_file = "../../../sasdata/example_data/1d_data/33837rear_1D_1.75_16.5_NXcanSAS.h5"
test_file = "../../../sasdata/example_data/2d_data/BAM_2D.h5"
# test_file = "../../../sasdata/example_data/2d_data/14250_2D_NoDetInfo_NXcanSAS_v3.h5"
# test_file = "../../../sasdata/example_data/2d_data/33837rear_2D_1.75_16.5_NXcanSAS_v3.h5"
#test_file = "../../../test/test_files/data/nxcansas_1Dand2D_multisasdata.h5"

logger = logging.getLogger(__name__)

Local_Value_Type = Value_Type | np.ndarray | bytes


def decode_attribute(value: Local_Value_Type):
    """
    Give an attribute as text if it is text. HDF5 can store strings with a variable length (h5py gives ``str``) or with a
    fixed length (h5py gives ``bytes``), and arrays of either, so the same file written by different software may give
    different types. Anything that is not a string is returned unchanged.
    """
    if isinstance(value, bytes):  # includes np.bytes_
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.dtype.kind in ("S", "O"):
        return np.array([decode_attribute(item) for item in value.ravel()], dtype=object).reshape(value.shape)
    return value


def attributes_of(node: HDF5Group) -> dict:
    """All the attributes of an HDF5 group or dataset, with strings decoded."""
    return {name: decode_attribute(node.attrs[name]) for name in node.attrs}


def is_string_dtype(dtype: h5py.string_dtype) -> bool:
    """True for fixed length strings and variable length strings."""
    if dtype.kind in ("S", "U"):
        return True
    return dtype.kind == "O" and bool(dtype.metadata) and dtype.metadata.get("vlen") in (str, bytes)


def recurse_hdf5(hdf5_entry: HDF5Dataset | HDF5Group):
    if isinstance(hdf5_entry, HDF5Dataset):

        attributes = attributes_of(hdf5_entry)

        if isinstance(hdf5_entry.dtype, np.dtypes.BytesDType):
            data = hdf5_entry[()][0].decode("utf-8")

            return SASDataDataset[str](
                name=hdf5_entry.name, data=data, attributes=attributes
            )

        else:
            data = np.array(hdf5_entry, dtype=hdf5_entry.dtype)

            return SASDataDataset[np.ndarray](
                name=hdf5_entry.name, data=data, attributes=attributes
            )

    elif isinstance(hdf5_entry, HDF5Group):
        return SASDataGroup(
            name=hdf5_entry.name,
            children={key: recurse_hdf5(hdf5_entry[key]) for key in hdf5_entry.keys()},
            attributes=attributes_of(hdf5_entry),
        )

    else:
        raise TypeError(
            f"Unknown type found during HDF5 parsing: {type(hdf5_entry)} ({hdf5_entry})"
        )


GET_UNITS_FROM_ELSEWHERE = units.meters

# The components of a vector quantity that is stored as one dataset (e.g. Q holding Qx, Qy and Qz), in the order they
# are stored in the file.
VECTOR_COMPONENTS = ("x", "y", "z")


def attribute_names(value: list) -> list[str]:
    """
    The names held in an attribute of a data group. These may be a single string, a comma separated string (``"Q,Q"``)
    or an array of strings (``["Q", "Q"]``), and h5py may give any of them as bytes.
    """
    if value is None:
        return []
    names: list[str] = []
    for item in np.atleast_1d(value).ravel().tolist():
        if isinstance(item, bytes):
            item = item.decode("utf-8", errors="replace")
        names.extend(part.strip() for part in str(item).split(",") if part.strip())
    return names


def data_axes(node: SASDataGroup) -> list[str]:
    """The names of the axes of the signal in a data group, in order, with repeats (``["Q", "Q"]`` for 2D data)."""
    for key in ("I_axes", "axes"):
        if key in node.attributes:
            return attribute_names(node.attributes[key])
    return []


def component_axis(shape: tuple[int, ...], signal_shape: tuple[int, ...] | None) -> int | None:
    """The axis of an array along which the components of a vector are stored, so that removing it leaves the shape of
    the signal. Returns None if the shape doesn't fit."""
    if signal_shape is None:
        return 0 if len(shape) > 1 else None
    if len(shape) != len(signal_shape) + 1:
        return None
    for axis in range(len(shape)):
        if tuple(shape[:axis]) + tuple(shape[axis + 1:]) == tuple(signal_shape):
            return axis
    return None


def split_vector(name: str, quantity: Quantity, count: int, signal_shape, id_header) -> dict[str, Quantity]:
    """
    Split a quantity holding the components of a vector (Qx, Qy, Qz in that order, along an axis of the array) into
    one quantity for each component. ``count`` is the number of times the name is given in the axes of the signal, which
    is the number of components that must be present.
    """
    values = np.asarray(quantity.value)
    axis = component_axis(values.shape, signal_shape)
    if axis is None:
        raise ValueError(
            f"{name} is given {count} times in the axes of the data, so it must hold {count} components, "
            f"but its shape {values.shape} does not fit the shape of the data {signal_shape}"
        )
    components = np.moveaxis(values, axis, 0)
    if not count <= components.shape[0] <= len(VECTOR_COMPONENTS):
        raise ValueError(
            f"{name} is given {count} times in the axes of the data, but holds {components.shape[0]} components"
        )
    errors = np.moveaxis(np.asarray(quantity.standard_error.value), axis, 0) if quantity.has_error else None
    split: dict[str, Quantity] = {}
    for index in range(components.shape[0]):
        suffix = VECTOR_COMPONENTS[index]
        component = NamedQuantity(
            name=f"{quantity.name}{suffix}", value=components[index], units=quantity.units, id_header=id_header
        )
        if errors is not None:
            component = component.with_standard_error(Quantity(errors[index], quantity.units))
        split[f"{name}{suffix}"] = component
    return split


def connected_data(node: SASDataGroup, name_prefix="", metadata=None) -> dict[str, Quantity]:
    """In the context of NeXus files, load a group of data entries that are organised together
    match up the units and errors with their values"""
    # Gather together data with its error terms

    uncertainty_map = {}
    uncertainties = set()
    resolutions = set()
    entries = {}

    # NXcanSAS says how the datasets fit together with attributes of the data group
    signal_names = attribute_names(node.attributes.get("signal"))
    signal_uncertainty = next(iter(attribute_names(
        node.attributes.get("I_uncertainties", node.attributes.get("I_uncertainty"))
    )), None)

    for name in node.children:
        child = node.children[name]

        if hasattr(child, "children"):
            # Some files include other metadata that gives various reduction steps within the data - Ignore
            continue

        if "units" in child.attributes and child.attributes["units"]:
            units = parse(child.attributes["units"])
        else:
            units = GET_UNITS_FROM_ELSEWHERE

        quantity = NamedQuantity(name=child.name, value=child.data, units=units, id_header=metadata.id_header)

        # Turns out people can't be trusted to use the same keys here
        if "uncertainty" in child.attributes or "uncertainties" in child.attributes:
            try:
                uncertainty_name = child.attributes["uncertainty"]
            except:
                uncertainty_name = child.attributes["uncertainties"]
            uncertainty_map[name] = uncertainty_name
            uncertainties.add(uncertainty_name)
        elif signal_uncertainty and name in signal_names:
            # The uncertainty of the signal is only named by the group
            uncertainty_map[name] = signal_uncertainty
            uncertainties.add(signal_uncertainty)
        if "resolutions" in child.attributes:
            # A single name, or an array of names when there are several resolutions (e.g. slit smearing)
            for resolutions_name in np.atleast_1d(child.attributes["resolutions"]):
                if isinstance(resolutions_name, bytes):
                    resolutions_name = resolutions_name.decode()
                resolutions.add(str(resolutions_name))

        entries[name] = quantity

    output : dict[str, Quantity] = {}

    for name, entry in entries.items():
        if name not in uncertainties:
            if name in uncertainty_map:
                uncertainty = entries[uncertainty_map[name]]
                new_entry = entry.with_standard_error(uncertainty)
                output[name] = new_entry
            elif name in resolutions and not str(name).startswith('dQ'):
                # Resolutions are sometimes labeled as Qdev - set to dQ in this case
                output['dQ'] = entry
            else:
                output[name] = entry

    return name_data_from_attributes(node, output, metadata.id_header if metadata is not None else "")


def name_data_from_attributes(node: SASDataGroup, data: dict[str, Quantity], id_header="") -> dict[str, Quantity]:
    """
    Give the datasets of a data group the names used for the data (Q, I, mask, ...) according to the attributes of the
    group, rather than the names the datasets happen to have in the file:

    * ``signal`` names the dataset of the intensity, which is called I.
    * ``mask`` names the dataset that says which points to ignore, which is called mask.
    * ``I_axes`` names the dataset of each axis. If a name is repeated (``["Q", "Q"]``) then the dataset holds one
      component of the vector for each time it is repeated, which are Qx, Qy and Qz in that order.
    """
    signal_names = attribute_names(node.attributes.get("signal"))
    if signal_names and signal_names[0] in data and signal_names[0] != "I" and "I" not in data:
        data["I"] = data.pop(signal_names[0])

    mask_names = attribute_names(node.attributes.get("mask"))
    if mask_names and mask_names[0] in data and "mask" not in data:
        mask = data.pop(mask_names[0])
        # A mask is only ever on or off, whatever units the file gives the dataset
        data["mask"] = NamedQuantity(name=mask.name, value=mask.value, units=units.none, id_header=id_header)

    signal_shape = np.shape(data["I"].value) if "I" in data else None
    for axis, count in Counter(data_axes(node)).items():
        if count > 1 and axis in data:
            vector = data.pop(axis)
            data.update(split_vector(axis, vector, count, signal_shape, id_header))

    return data


def choose_dataset_type(data_contents: dict[str, Quantity], axes: list[str]):
    """Choose the dataset type from the axes of the data if they are known, otherwise from the quantities loaded."""
    if axes and all(axis.startswith("Q") for axis in axes):
        match len(axes):
            case 1:
                return one_dim
            case 2:
                return two_dim
            case 3:
                return three_dim
    if "Qz" in data_contents:
        return three_dim
    if "Qy" in data_contents:
        return two_dim
    return one_dim

### Begin metadata parsing code

def get_canSAS_class(node : HDF5Group) -> str | None:
    # Check if attribute exists
    if "canSAS_class" in node.attrs:
        return decode_attribute(node.attrs["canSAS_class"])
    elif "NX_class" in node.attrs:
        cls = NX2SAS_class(decode_attribute(node.attrs["NX_class"]))
        # note that sastransmission groups have a
        # NX_class of NXdata but a canSAS_class of SAStransmission_spectrum
        # which is ambiguous because then how can one tell if it is a SASdata
        # or a SAStransmission_spectrum object from the NX_class?
        if node.name.lower().startswith("sastransmission"):
            cls = 'SAStransmission_spectrum'
        return cls

    return None

def NX2SAS_class(cls : str) -> str | None:
    # converts NX class names to canSAS class names
    mapping = {
        "NXentry": "SASentry",
        "NXdata": "SASdata",
        "NXdetector": "SASdetector",
        "NXinstrument": "SASinstrument",
        "NXnote": "SASnote",
        "NXprocess": "SASprocess",
        "NXcollection": "SASprocessnote",
        "NXsample": "SASsample",
        "NXsource": "SASsource",
        "NXaperture": "SASaperture",
        "NXcollimator": "SAScollimation",

        "SASentry": "SASentry",
        "SASdata": "SASdata",
        "SASdetector": "SASdetector",
        "SASinstrument": "SASinstrument",
        "SASnote": "SASnote",
        "SASprocess": "SASprocess",
        "SASprocessnote": "SASprocessnote",
        "SAStransmission_spectrum": "SAStransmission_spectrum",
        "SASsample": "SASsample",
        "SASsource": "SASsource",
        "SASaperture": "SASaperture",
        "SAScollimation": "SAScollimation",
    }
    if isinstance(cls, bytes):
        cls = cls.decode()
    return mapping.get(cls, None)

def find_canSAS_key(node: HDF5Group, canSAS_class: str):
    matches = []

    for key, item in node.items():
        if decode_attribute(item.attrs.get("canSAS_class")) == canSAS_class:
            matches.append(key)

    return matches

def parse_quantity(node : HDF5Group) -> Quantity[float]:
    """Pull a single quantity with units out of an HDF5 node"""
    magnitude = parse_float(node)
    unit = decode_attribute(node.attrs["units"])
    return Quantity(magnitude, parse(unit))

def parse_string(node : HDF5Group) -> str:
    """Access string data from a node"""
    if node.shape == (): # scalar dataset
        return node.asstr()[()]
    else: # vector dataset
        return node.asstr()[0]

def parse_float(node: HDF5Group) -> float:
    """Return the first element (or scalar) of a numeric dataset as float."""
    if node.shape == ():
        return float(node[()].astype(str))
    else:
        return float(node[0].astype(str))

def opt_parse[T](node: HDF5Group, key: str, subparser: Callable[[HDF5Group], T], ignore_case=False) -> T | None:
    """Parse a subnode if it is present"""
    if ignore_case: # ignore the case of the key
        key = next((k for k in node.keys() if k.lower() == key.lower()), None)
    if key in node:
        return subparser(node[key])
    return None

def attr_parse(node: HDF5Group, key: str) -> str | None:
    """Parse an attribute if it is present"""
    if key in node.attrs:
        return decode_attribute(node.attrs[key])
    return None


def parse_aperture(node : HDF5Group) -> Aperture:
    distance = opt_parse(node, "distance", parse_quantity)
    name = attr_parse(node, "name")
    size = opt_parse(node, "size", parse_vec3)
    size_name = None
    type_ = attr_parse(node, "type")
    if size:
        size_name = attr_parse(node["size"], "name")
    else:
        size_name = None
    return Aperture(distance=distance, size=size, size_name=size_name, name=name, type_=type_)

def parse_beam_size(node : HDF5Group) -> BeamSize:
    name = attr_parse(node, "name")
    size = parse_vec3(node)
    return BeamSize(name=name, size=size)

def parse_source(node : HDF5Group) -> Source:
    radiation = opt_parse(node, "radiation", parse_string)
    beam_shape = opt_parse(node, "beam_shape", parse_string)
    beam_size = opt_parse(node, "beam_size", parse_beam_size)
    wavelength = opt_parse(node, "wavelength", parse_quantity)
    if wavelength is None:
        wavelength = opt_parse(node, "incident_wavelength", parse_quantity)
    wavelength_min = opt_parse(node, "wavelength_min", parse_quantity)
    wavelength_max = opt_parse(node, "wavelength_max", parse_quantity)
    wavelength_spread = opt_parse(node, "wavelength_spread", parse_quantity)
    if wavelength_spread is None:
        wavelength_spread = opt_parse(node, "incident_wavelength_spread", parse_quantity)
    return Source(
        radiation=radiation,
        beam_shape=beam_shape,
        beam_size=beam_size,
        wavelength=wavelength,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        wavelength_spread=wavelength_spread,
    )

def parse_vec3(node : HDF5Group) -> Vec3:
    """Parse a measured 3-vector"""
    x = opt_parse(node, "x", parse_quantity)
    y = opt_parse(node, "y", parse_quantity)
    z = opt_parse(node, "z", parse_quantity)
    return Vec3(x=x, y=y, z=z)

def parse_rot3(node : HDF5Group) -> Rot3:
    """Parse a measured rotation"""
    roll = opt_parse(node, "roll", parse_quantity)
    pitch = opt_parse(node, "pitch", parse_quantity)
    yaw = opt_parse(node, "yaw", parse_quantity)
    return Rot3(roll=roll, pitch=pitch, yaw=yaw)

def parse_detector(node : HDF5Group) -> Detector:
    name = opt_parse(node, "name", parse_string)
    distance = opt_parse(node, "SDD", parse_quantity)
    offset = opt_parse(node, "offset", parse_vec3)
    orientation = opt_parse(node, "orientation", parse_rot3)
    beam_center = opt_parse(node, "beam_center", parse_vec3)
    pixel_size = opt_parse(node, "pixel_size", parse_vec3)
    slit_length = opt_parse(node, "slit_length", parse_quantity)

    return Detector(name=name,
                    distance=distance,
                    offset=offset,
                    orientation=orientation,
                    beam_center=beam_center,
                    pixel_size=pixel_size,
                    slit_length=slit_length)



def parse_collimation(node : HDF5Group) -> Collimation:
    length = opt_parse(node, "length", parse_quantity)

    keys = find_canSAS_key(node, "SASaperture")
    keys = list(keys) if keys is not None else []  # list([1,2,3]) returns [1,2,3] and list("string") returns ["string"]
    apertures = [parse_aperture(node[p]) for p in keys]  # Empty list of keys will give an empty collimations list

    return Collimation(length=length, apertures=apertures)


def parse_instrument(node : HDF5Group) -> Instrument:
    keys = find_canSAS_key(node, "SAScollimation")
    keys = list(keys) if keys is not None else []  # list([1,2,3]) returns [1,2,3] and list("string") returns ["string"]
    collimations = [parse_collimation(node[p]) for p in keys]  # Empty list of keys will give an empty collimations list

    keys = find_canSAS_key(node, "SASdetector")
    keys = list(keys) if keys is not None else []  # list([1,2,3]) returns [1,2,3] and list("string") returns ["string"]
    detector = [parse_detector(node[p]) for p in keys]  # Empty list of keys will give an empty collimations list

    keys = find_canSAS_key(node, "SASsource")
    source = parse_source(node[keys[0]]) if keys is not None and any(keys) else None

    return Instrument(
        collimations=collimations,
        detector=detector,
        source=source,
    )

def parse_sample(node : HDF5Group) -> Sample:
    name = attr_parse(node, "name")
    sample_id = opt_parse(node, "ID", parse_string)
    thickness = opt_parse(node, "thickness", parse_quantity)
    transmission = opt_parse(node, "transmission", parse_float)
    temperature = opt_parse(node, "temperature", parse_quantity)
    position = opt_parse(node, "position", parse_vec3)
    orientation = opt_parse(node, "orientation", parse_rot3)
    details : list[str] = sum([list(node[d].asstr()[()]) for d in node if "details" in d], [])
    return Sample(name=name,
                  sample_id=sample_id,
                  thickness=thickness,
                  transmission=transmission,
                  temperature=temperature,
                  position=position,
                  orientation=orientation,
                  details=details)

def parse_term(node : HDF5Group) -> tuple[str, str | Quantity[float]] | None:
    name = attr_parse(node, "name")
    unit = attr_parse(node, "unit")
    value = attr_parse(node, "value")
    if name is None or value is None:
        return None
    if unit and unit.strip():
        return (name, Quantity(float(value), units.symbol_lookup[unit]))
    return (name, value)


def parse_process(node : HDF5Group) -> Process:
    name = opt_parse(node, "name", parse_string)
    date = opt_parse(node, "date", parse_string)
    description = opt_parse(node, "description", parse_string)
    term_values = [parse_term(node[n]) for n in node if "term" in n]
    terms = {tup[0]: tup[1] for tup in term_values if tup is not None}
    notes = [parse_string(node[n]) for n in node if "note" in n]
    return Process(name=name, date=date, description=description, terms=terms, notes=notes)

def raw_unitless_contents(node: HDF5Dataset) -> Quantity | str:
    """
    The contents of a dataset with no units, for the raw metadata. Consumers of the raw metadata expect each point to
    be a string or a Quantity, and not a bare array.
    Numbers are given as a Quantity with no units, with a single value instead of an array of one, and anything that
    isn't a number as text.
    """
    data = np.asarray(node[()] if node.shape == () else node[:])
    if data.dtype.kind not in "biuf":
        return str(data.item()) if data.size == 1 else str(data.tolist())
    if data.size == 1:
        data = data.reshape(-1)[0]
    return Quantity(data, units.none, id_header=node.name)


def load_raw(node: HDF5Group | HDF5Dataset) -> MetaNode:
    name = node.name.split("/")[-1]
    match node:
        case HDF5Group():
            attrib = attributes_of(node)
            contents = [load_raw(node[v]) for v in node]
            return MetaNode(name=name, attrs=attrib, contents=contents)
        case HDF5Dataset(dtype=dt):
            attrib = attributes_of(node)
            if is_string_dtype(dt):
                if "units" in attrib:
                    contents = parse_string(node)
                else:
                    contents = parse_string(node)
            else:
                if "units" in attrib and attrib["units"]:
                    data = node[()] if node.shape == () else node[:]
                    contents = Quantity(data, parse(attrib["units"]), id_header=node.name)
                else:
                    contents = raw_unitless_contents(node)
            return MetaNode(name=name, attrs=attrib, contents=contents)
        case _:
            raise RuntimeError(f"Cannot load raw data of type {type(node)}")

def parse_metadata(node : HDF5Group) -> Metadata:
    # parse the metadata groups
    keys = find_canSAS_key(node, "SASinstrument")
    keys = list(keys) if keys else []  # list([1,2,3]) returns [1,2,3] and list("string") returns ["string"]
    instrument = parse_instrument(node[keys[0]]) if keys else None

    keys = find_canSAS_key(node, "SASsample")
    keys = list(keys) if keys else []  # list([1,2,3]) returns [1,2,3] and list("string") returns ["string"]
    sample = parse_sample(node[keys[0]]) if keys else None

    keys = find_canSAS_key(node, "SASprocess")
    keys = list(keys) if keys else []  # list([1,2,3]) returns [1,2,3] and list("string") returns ["string"]
    process = [parse_process(node[p]) for p in keys]  # Empty list of keys will give an empty collimations list

    # parse the datasets
    title = opt_parse(node, "title", parse_string)
    run = [parse_string(node[r]) for r in node if "run" in r]
    definition = opt_parse(node, "definition", parse_string)

    # load the entire node recursively into a raw object
    raw = load_raw(node)

    return Metadata(
        process=process,
        instrument=instrument,
        sample=sample,
        title=title,
        run=run,
        definition=definition,
        magnetic=None,  # NOTE: Magnetic is not in the CANSAS format so this is left to None.
        raw=raw,
    )


# The HDF5 format signature. It is normally at the start of the file, but may be offset by a user block whose size is
# 512 bytes or a larger power of two.
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


class HDF5Importer(Importer):
    """Importer for NXcanSAS (and older SasView canSAS) HDF5 files."""

    name = "NXcanSAS HDF5"
    priority = 10

    @classmethod
    def can_import(cls, source: Source_Type) -> bool:
        """The file is HDF5 if the HDF5 format signature is found at offset 0 or at a user block boundary."""
        if isinstance(source, (str, Path)):
            try:
                return h5py.is_hdf5(source)
            except Exception:
                return False
        header = read_header(source, size=SNIFF_SIZE)
        offset = 0
        while offset + len(HDF5_SIGNATURE) <= len(header):
            if header[offset:offset + len(HDF5_SIGNATURE)] == HDF5_SIGNATURE:
                return True
            offset = 512 if offset == 0 else offset * 2
        return False

    def load_data(self, source: Source_Type) -> dict[str, SasMeasurement]:
        """Load all SASentry groups in an HDF5 file"""
        filename = source
        with h5py.File(filename, "r") as f:
            loaded_data: dict[str, SasMeasurement] = {}

            for root_key in f.keys():
                entry = f[root_key]

                # if this is actually a SASentry
                if not get_canSAS_class(entry) == 'SASentry':
                    continue
                data_contents : dict[str, Quantity] = {}
                axes: list[str] = []

                entry_keys = entry.keys()

                if not [k for k in entry_keys if get_canSAS_class(entry[k])=='SASdata']:
                    logger.warning("No sasdata or data key")
                    logger.warning(f"Known keys: {[k for k in entry_keys]}")

                metadata = parse_metadata(f[root_key])

                for key in entry_keys:
                    component = entry[key]
                    if get_canSAS_class(entry[key])=='SASdata':
                        datum = recurse_hdf5(component)
                        data_contents = connected_data(datum, str(filename), metadata)
                        axes = data_axes(datum)

                dataset_type = choose_dataset_type(data_contents, axes)

                # Clean out the data from the metadata
                ignore_data_in_metadata = dataset_type.required + dataset_type.optional
                for c in metadata.raw.contents:
                    if type(c) is MetaNode and type(c.contents) is list:
                        c.contents = [
                            n
                            for n in c.contents
                            if type(n) is not MetaNode
                            or n.name not in ignore_data_in_metadata
                        ]

                entry_key = (
                    decode_attribute(entry.attrs["sasview_key"])
                    if "sasview_key" in entry.attrs
                    else root_key
                )

                loaded_data[entry_key] = SasMeasurement(
                        name=metadata.title if metadata.title else entry_key,
                        dataset_type=dataset_type,
                        data_contents=data_contents,
                        metadata=metadata,
                        verbose=False,
                    )

            return loaded_data


if __name__ == "__main__":
    data = HDF5Importer().load_data(test_file)

    for dataset in data.values():
        print(dataset.summary())
