import json
import typing
from typing import Any

import h5py
import numpy as np
from h5py._hl.group import Group as HDF5Group

from sasdata import dataset_types
from sasdata.abscissa import Abscissa
from sasdata.dataset_types import DatasetType
from sasdata.metadata import DerivedMetadata, Metadata, MetadataEncoder
from sasdata.quantities.quantity import NamedQuantity, Quantity


def _rebuild_quantity(quantity: Quantity, reshape) -> Quantity:
    """
    A copy of a quantity (and its standard error, if it has one) with its values passed through ``reshape``.
    Named quantities stay named quantities. Anything else (including quantities derived from others, whose values are
    calculated) becomes a plain quantity holding the values.
    """
    value = reshape(np.asarray(quantity.value))
    error = reshape(np.asarray(quantity.standard_error.value)) if quantity.has_error else None
    if type(quantity) is NamedQuantity:
        return NamedQuantity(
            name=quantity.name, value=value, units=quantity.units, standard_error=error, id_header=quantity._id_header
        )
    return Quantity(
        value, quantity.units, standard_error=error, hash_seed=quantity._hash_seed, name=quantity.name,
        id_header=quantity._id_header,
    )


class SasData:
    """General object containing data in the SasView ecosystem"""

    def __init__(
        self,
        name: str,
        ordinate: Quantity,
        abscissae: Abscissa,
        mask: Quantity,
        dependents: list["SasData"],
        metadata: Metadata | None = None,
    ):
        self.name = name
        self._ordinate = ordinate
        self._abscissae = abscissae
        self._mask = mask
        self.dependents = dependents
        if metadata:
            self.metadata = metadata
        else:
            self.metadata = Metadata.initialise_empty()

    @property
    def ordinate(self) -> Quantity:
        return self._ordinate

    @property
    def abscissae(self) -> Abscissa:
        return self._abscissae

    @property
    def mask(self) -> Quantity:
        return self._mask

    def scatter_data(self):
        """Return data in the coordinate/value form [(x1, x2, x3, y)...]"""


class SasDerivedMeasurement(SasData):
    """General object sas measurement that has not come directly from a file,
    for example, the difference between two datasets"""

    def __init__(
        self,
        name: str,
        ordinate: Quantity,
        abscissae: Abscissa,
        mask: Quantity,
        dependents: list["SasData"],
        metadata: DerivedMetadata,
    ):
        super().__init__(
            name=name, ordinate=ordinate, abscissae=abscissae, mask=mask, dependents=dependents, metadata=metadata
        )


class SasMeasurement(SasData):
    def __init__(
        self,
        name: str,
        data_contents: dict[str, Quantity],
        dataset_type: DatasetType,
        metadata: Metadata | None = None,
        verbose: bool = False,
    ):
        self.name = name
        # validate data contents
        if not all([key in dataset_type.optional or key in dataset_type.required for key in data_contents]):
            raise ValueError(f"Columns don't match the dataset type: {[key for key in data_contents]}")
        self._data_contents, self._shape = self._flatten(data_contents, dataset_type)
        self._verbose = verbose

        if metadata:
            self.metadata = metadata
        else:
            self.metadata = Metadata.initialise_empty()


        # TODO: Could this be optional?
        self.dataset_type: DatasetType = dataset_type

        # Components that need to be organised after creation
        self._mask = None  # TODO: fill out
        self.model_requirements = None  # TODO: fill out

    @staticmethod
    def _flatten(
        data_contents: dict[str, Quantity], dataset_type: DatasetType
    ) -> tuple[dict[str, Quantity], tuple[int, ...]]:
        """
        Data with more than one dimension (2D and 3D data) is stored as one dimensional arrays, so every such dataset
        has the same layout whatever file it came from, and the shape of the data is kept separately.

        Returns the contents, flattened, and the native shape of the data. Anything that doesn't have the same shape as
        the intensity (e.g. a single value) is left alone.
        """
        # Contents that haven't been turned into quantities yet (e.g. dictionaries from JSON) can't be reshaped
        quantities = {key: value for key, value in data_contents.items() if isinstance(value, Quantity)}
        reference = quantities.get("I")
        if reference is None and quantities:
            reference = next(iter(quantities.values()))
        shape = tuple(np.shape(reference.value)) if reference is not None else ()
        if dataset_type not in (dataset_types.two_dim, dataset_types.three_dim) or len(shape) <= 1:
            return data_contents, shape

        # Axes can be given once along each dimension of a grid (Qx of length 2 and Qy of length 5 for 2 x 5 data).
        # Every point needs a value of each axis to be flat, so those are expanded to the whole grid.
        axes = [axis for axis in ("Qx", "Qy", "Qz") if axis in quantities][: len(shape)]
        data_contents = dict(data_contents)
        for dimension, axis in enumerate(axes):
            quantity = quantities[axis]
            if np.ndim(quantity.value) == 1 and np.shape(quantity.value)[0] == shape[dimension] != int(np.prod(shape)):
                grid = [1] * len(shape)
                grid[dimension] = shape[dimension]
                data_contents[axis] = _rebuild_quantity(
                    quantity, lambda values: np.broadcast_to(values.reshape(grid), shape)
                )

        flattened = {}
        for key, quantity in data_contents.items():
            if isinstance(quantity, Quantity) and tuple(np.shape(quantity.value)) == shape:
                quantity = _rebuild_quantity(quantity, np.ravel)
            flattened[key] = quantity
        return flattened, shape

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape the data had in its source (e.g. the detector grid for 2D data). Its arrays are all flat."""
        return self._shape

    @property
    def is_flattened(self) -> bool:
        """True if the data was stored with more than one dimension and has been flattened"""
        return len(self._shape) > 1

    def in_native_shape(self, key: str) -> Quantity:
        """
        The quantity called ``key`` (and its standard error) reshaped to the shape of the data in its source.
        Quantities that don't have a value for every point, which were never flattened, are returned as they are.

        The arrays are views of the stored data, not copies, so they should not be changed in place.
        """
        quantity = self._data_contents[key]
        if self.is_flattened and isinstance(quantity, Quantity) and np.size(quantity.value) == int(np.prod(self._shape)) and np.ndim(quantity.value) == 1:
            return _rebuild_quantity(quantity, lambda values: np.reshape(values, self._shape))
        return quantity

    def native_contents(self) -> dict[str, Quantity]:
        """All the quantities of the data in the shape of the source (see :meth:`in_native_shape`)"""
        return {key: self.in_native_shape(key) for key in self._data_contents}

    # TODO: Handle the other data types.
    @property
    def ordinate(self) -> Quantity:
        match self.dataset_type:
            case dataset_types.one_dim | dataset_types.two_dim | dataset_types.three_dim | dataset_types.angle_dim:
                return self._data_contents["I"]
            case dataset_types.sesans:
                return self._data_contents["Depolarisation"]
            case _:
                return None

    @property
    def abscissae(self) -> Abscissa:
        match self.dataset_type:
            case dataset_types.one_dim:
                return Abscissa.determine([self._data_contents["Q"]], self.ordinate)
            case dataset_types.two_dim:
                return Abscissa.determine([self._data_contents["Qx"], self._data_contents["Qy"]], self.ordinate)
            case dataset_types.angle_dim:
                return Abscissa.determine([self._data_contents["Phi"]], self.ordinate)
            case dataset_types.three_dim:
                return Abscissa.determine(
                    [self._data_contents["Qx"], self._data_contents["Qy"], self._data_contents["Qz"]], self.ordinate
                )
            case dataset_types.sesans:
                return Abscissa.determine([self._data_contents["SpinEchoLength"]], self.ordinate)
            case _:
                return None

    def __getitem__(self, item: str):
        return self._data_contents[item]

    def summary(self, indent="  "):
        s = f"{self.name}\n"

        for data in sorted(self._data_contents, reverse=True):
            s += f"{indent}{data}\n"

        s += "Metadata:\n"
        s += "\n"
        s += self.metadata.summary()

        return s

    @staticmethod
    def from_json(obj):
        return SasMeasurement(
            name=obj["name"],
            dataset_type=DatasetType(
                name=obj["type"]["name"],
                required=obj["type"]["required"],
                optional=obj["type"]["optional"],
                expected_orders=obj["type"]["expected_orders"],
            ),
            data_contents=obj["data_contents"],
            metadata=Metadata.from_json(obj["metadata"]),
        )

    def _save_h5(self, sasentry: HDF5Group):
        """Export data into HDF5 file"""
        sasentry.attrs["name"] = self.name
        self.metadata.as_h5(sasentry)

        # We export each data set into its own entry, so we only ever
        # need sasdata01
        group = sasentry.create_group("sasdata01")
        for idx, (key, sasdata) in enumerate(self._data_contents.items()):
            sasdata.as_h5(group, key)

    @staticmethod
    def save_h5(data: dict[str, typing.Self], path: str | typing.BinaryIO):
        with h5py.File(path, "w") as f:
            for idx, (key, data) in enumerate(data.items()):
                sasentry = f.create_group(f"sasentry{idx + 1:02d}")
                if not key.startswith("sasentry"):
                    sasentry.attrs["sasview_key"] = key
                data._save_h5(sasentry)

    @staticmethod
    def deserialise(data: str) -> "SasData":
        json_data = json.loads(data)
        return SasData.deserialise_json(json_data)

    @staticmethod
    def deserialise_json(json_data: dict) -> "SasData":
        name = json_data["name"]
        data_contents = {}
        dataset_type = json_data["dataset_type"]  # TODO: update when DatasetType is more finalized
        metadata = json_data["metadata"].deserialise_json()
        for quantity in json_data["data_contents"]:
            data_contents[quantity["label"]] = Quantity.deserialise_json(quantity)
        return SasData(name, data_contents, dataset_type, metadata)


    # TODO: fix serializers eventually
    def _serialise_json(self) -> dict[str, Any]:
        data = []
        for d in self._data_contents:
            quantity = self._data_contents[d]
            quantity["label"] = d
            data.append(quantity)
        return {
            "name": self.name,
            "data_contents": data,
            "dataset_type": None,  # TODO: update when DatasetType is more finalized
            "verbose": self._verbose,
            "metadata": self.metadata.serialise_json(),
            "mask": {},
            "model_requirements": {},
        }


class SasDataEncoder(MetadataEncoder):
    def default(self, obj):
        match obj:
            case DatasetType():
                return {
                    "name": obj.name,
                    "required": obj.required,
                    "optional": obj.optional,
                    "expected_orders": obj.expected_orders,
                }
            case SasData():
                return {
                    "name": obj.name,
                    "data_contents": obj._data_contents,
                    "type": obj.dataset_type,
                    "mask": obj.mask,
                    "metadata": obj.metadata,
                    "model_requirements": obj.model_requirements,
                }
            case _:
                return super().default(obj)


def sasdata_reader2D_converter(data2d: SasData | None = None) -> SasData:
    """
    convert old 2d format opened by IhorReader or danse_reader
    to new 2D SasData format
    This is mainly used by the Readers

    :param data2d: SasData object with 2D arrays
    :return: SasData object with 1D arrays

    """
    if data2d._data_contents["I"] is None or data2d.x_bins is None or data2d.y_bins is None:
        raise ValueError("Can't convert this data: data=None...")
    new_x = np.tile(data2d.x_bins, (len(data2d.y_bins), 1))
    new_y = np.tile(data2d.y_bins, (len(data2d.x_bins), 1))
    new_y = new_y.swapaxes(0, 1)

    new_data = data2d._data_contents["I"].value.flatten()
    qx_data = new_x.flatten()
    qy_data = new_y.flatten()
    err_data = np.sqrt(data2d._data_contents["I"].variance.value)
    if not data2d._data_contents["I"].has_error or np.any(err_data <= 0):
        new_err_data = np.sqrt(np.abs(new_data))
    else:
        new_err_data = err_data.flatten()
    mask = np.ones(len(new_data), dtype=bool)

    data2d._data_contents["I"].value = new_data
    data2d._data_contents["I"].variance.value = new_err_data**2
    data2d._data_contents["Qx"].value = qx_data
    data2d._data_contents["Qy"].value = qy_data
    data2d._mask = mask

    return data2d
