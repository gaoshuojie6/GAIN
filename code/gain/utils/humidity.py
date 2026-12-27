"""Conversions between GMCORE dry-air mixing ratio and specific humidity."""
from __future__ import annotations

import numpy as np


def dry_mixing_ratio_to_specific_humidity(qv):
    """Convert dry-air mixing ratio r to specific humidity q."""
    values = np.asarray(qv)
    return values / (1.0 + values)


def specific_humidity_to_dry_mixing_ratio(q):
    """Convert specific humidity q to dry-air mixing ratio r."""
    values = np.asarray(q)
    return values / (1.0 - values)


GMCORE_HUMIDITY_INTERFACE = "gmcore_specific_humidity_v1"
LEGACY_HUMIDITY_INTERFACE = "legacy_qv_as_q"


def gmcore_humidity_to_specific_humidity(dataset, *, interface=GMCORE_HUMIDITY_INTERFACE,
                                        humidity_variable="qv"):
    """Return an h2 dataset with qv represented as specific humidity.

    Native GMCORE qv is dry-air mixing ratio r. ML h2-compatible writers must
    mark qv with standard_name=specific_humidity to avoid a second conversion.
    Unmarked qv retains the native-GMCORE interpretation; archived unmarked ML
    files require an explicit metadata repair before use. The legacy interface
    is only for declared historical replay and never changes source bytes.
    """
    if interface not in (GMCORE_HUMIDITY_INTERFACE, LEGACY_HUMIDITY_INTERFACE):
        raise ValueError(f"Unknown GMCORE humidity interface: {interface}")
    result = dataset.copy(deep=False)
    result.attrs = dict(dataset.attrs, humidity_interface=interface)
    if interface == LEGACY_HUMIDITY_INTERFACE:
        return result
    qv = dataset[humidity_variable]
    representation = qv.attrs.get("humidity_representation")
    standard_name = qv.attrs.get("standard_name", "")
    if representation not in (None, "dry_air_mixing_ratio", "specific_humidity"):
        raise ValueError(f"Unknown qv humidity_representation: {representation}")
    is_specific = representation == "specific_humidity" or standard_name == "specific_humidity"
    if representation == "dry_air_mixing_ratio" and standard_name == "specific_humidity":
        raise ValueError("Contradictory qv humidity representation metadata")
    values = qv if is_specific else qv.copy(data=dry_mixing_ratio_to_specific_humidity(qv.data))
    attrs = dict(qv.attrs, standard_name="specific_humidity",
                 long_name="Specific humidity", units="kg kg-1",
                 humidity_representation="specific_humidity")
    if not is_specific:
        attrs.update(source_humidity_representation="dry_air_mixing_ratio",
                     humidity_conversion="q=r/(1+r)")
    result[humidity_variable] = values.assign_attrs(attrs)
    return result


def require_humidity_interface(dataset, interface):
    """Reject cached errors from another interface; untagged errors are legacy."""
    if interface not in (GMCORE_HUMIDITY_INTERFACE, LEGACY_HUMIDITY_INTERFACE):
        raise ValueError(f"Unknown GMCORE humidity interface: {interface}")
    actual = dataset.attrs.get("humidity_interface", LEGACY_HUMIDITY_INTERFACE)
    if actual != interface:
        raise ValueError(
            f"Humidity interface mismatch: cached {actual}, requested {interface}; "
            "use a fresh output root or explicitly request legacy_qv_as_q replay")
