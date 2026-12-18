"""
Deprecation helpers for the legacy data loaders, savers and data structures.

The legacy systems (``sasdata.dataloader``, ``sasdata.file_converter`` and ``sasdata.data_util.registry``) are replaced by:

* :class:`sasdata.data_io.importer.Importer` and its children in ``sasdata/data_io/importers`` for loading data,
* :class:`sasdata.data_io.exporter.Exporter` and its children in ``sasdata/data_io/exporters`` for saving data,
* :class:`sasdata.data.SasData` / :class:`sasdata.data.SasMeasurement` and :mod:`sasdata.metadata` for holding data.

Every deprecated class and function warns with a :class:`SasDataDeprecationWarning` that names the replacement and links
to it. The warning is only raised when the deprecated object is used from *outside* the legacy code, so a single call such
as ``Loader().load(...)`` produces one warning rather than one for every reader and data object created along the way.
The warning is attributed to the line of the caller.

To silence the warnings::

    import warnings
    from sasdata.deprecation import SasDataDeprecationWarning
    warnings.filterwarnings("ignore", category=SasDataDeprecationWarning)
"""

import functools
import inspect
import sys
import warnings
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

# Location of the new system. Links point at the default branch, where the refactored code lives once merged.
_REPO = "https://github.com/SasView/sasdata/blob/master/sasdata"

IMPORTER_URL = f"{_REPO}/data_io/importer.py"
EXPORTER_URL = f"{_REPO}/data_io/exporter.py"
ASCII_IMPORTER_URL = f"{_REPO}/data_io/importers/import_ascii.py"
HDF5_IMPORTER_URL = f"{_REPO}/data_io/importers/import_hdf5.py"
XML_IMPORTER_URL = f"{_REPO}/data_io/importers/import_xml.py"
SESANS_IMPORTER_URL = f"{_REPO}/data_io/importers/import_sesans.py"
PDH_IMPORTER_URL = f"{_REPO}/data_io/importers/import_pdh.py"
ASCII_EXPORTER_URL = f"{_REPO}/data_io/exporters/export_ascii.py"
HDF5_EXPORTER_URL = f"{_REPO}/data_io/exporters/export_nxcansas.py"
XML_EXPORTER_URL = f"{_REPO}/data_io/exporters/export_xml.py"
DATA_URL = f"{_REPO}/data.py"
METADATA_URL = f"{_REPO}/metadata.py"

# Modules that make up the legacy system. Use of a deprecated object from one of these modules does not warn: the
# caller was already warned when it used the legacy system from the outside.
LEGACY_MODULE_PREFIXES = (
    "sasdata.deprecation",  # a wrapped __init__ calling the wrapped __init__ of its parent class
    "sasdata.dataloader",
    "sasdata.file_converter",
    "sasdata.data_util.registry",
    "sasdata.data_util.manipulations",
)


class SasDataDeprecationWarning(DeprecationWarning):
    """Raised when a legacy sasdata loader, saver or data structure is used."""


def deprecation_message(name: str, replacement: str | None, link: str | None) -> str:
    """Build the text of a deprecation warning."""
    message = f"{name} is deprecated and will be removed in a future release of sasdata."
    if replacement:
        message += f" Use {replacement} instead."
    else:
        message += " The new data system (sasdata.data_io) has no equivalent yet."
    if link:
        message += f" See {link}"
    return message


def _called_from_legacy(stacklevel: int) -> bool:
    try:
        module = sys._getframe(stacklevel + 1).f_globals.get("__name__", "")
    except ValueError:  # the stack is not that deep
        return False
    return module.startswith(LEGACY_MODULE_PREFIXES)


def warn_deprecated(name: str, replacement: str | None, link: str | None, stacklevel: int = 1) -> None:
    """
    Warn that ``name`` is deprecated.

    :param name: Name of the deprecated object, as the user knows it.
    :param replacement: What to use instead. ``None`` if the new system has no equivalent yet.
    :param link: URL of the replacement.
    :param stacklevel: As for :func:`warnings.warn`: 1 attributes the warning to the function calling this one, 2 to
        that function's caller, and so on. No warning is issued if that frame is part of the legacy system.
    """
    if _called_from_legacy(stacklevel):
        return
    warnings.warn(deprecation_message(name, replacement, link), SasDataDeprecationWarning, stacklevel=stacklevel + 1)


def _note(replacement: str | None, link: str | None) -> str:
    text = f"Use {replacement} instead." if replacement else "The new data system has no equivalent yet."
    if link:
        text += f" See {link}"
    return f"\n\n.. warning:: Deprecated. {text}\n"


def deprecated_class(replacement: str | None, link: str | None, name: str | None = None) -> Callable[[type[T]], type[T]]:
    """
    Class decorator. Instantiating the class (or a subclass of it) from outside the legacy system warns.

    :param replacement: What to use instead, e.g. ``"sasdata.data_io.importer.Importer"``. ``None`` if there is none.
    :param link: URL of the replacement.
    :param name: Name to show in the warning. Defaults to the module and name of the class.
    """

    def decorate(cls: type[T]) -> type[T]:
        shown = name or f"{cls.__module__}.{cls.__qualname__}"
        original_init = cls.__init__

        @functools.wraps(original_init)
        def __init__(self, *args, **kwargs):
            warn_deprecated(shown, replacement, link, stacklevel=2)
            original_init(self, *args, **kwargs)

        cls.__init__ = __init__
        cls.__sasdata_deprecated__ = True
        cls.__doc__ = inspect.cleandoc(cls.__doc__ or "") + _note(replacement, link)
        return cls

    return decorate


def deprecated_function(replacement: str | None, link: str | None, name: str | None = None) -> Callable[[T], T]:
    """
    Function decorator. Calling the function from outside the legacy system warns.

    :param replacement: What to use instead. ``None`` if there is none.
    :param link: URL of the replacement.
    :param name: Name to show in the warning. Defaults to the module and name of the function.
    """

    def decorate(func: T) -> T:
        shown = name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warn_deprecated(shown, replacement, link, stacklevel=2)
            return func(*args, **kwargs)

        wrapper.__sasdata_deprecated__ = True
        wrapper.__doc__ = inspect.cleandoc(func.__doc__ or "") + _note(replacement, link)
        return wrapper

    return decorate
