"""Physical-domain checks for consumed, unnormalized background fields.

Terrain/missing-support NaNs are preserved. Finite nonphysical temperature or
specific humidity and infinities fail closed; callers never repair/clamp them.
"""
from __future__ import annotations

import numpy as np


class BackgroundPhysicsError(ValueError):
    """A background cannot be consumed without changing the scientific state."""

    def __init__(self, report):
        self.report = report
        location = ", ".join(f"{k}={v}" for k, v in report["first_location"].items()) or "scalar"
        super().__init__(
            f"nonphysical background {report['variable']}: {report['rule']}; "
            f"first value={report['first_value']} at {location}; "
            f"invalid_count={report['invalid_count']}"
            + (f"; source={report['source_path']}" if report.get("source_path") else "")
        )


def _coordinate_value(value):
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_background_values(variable, values, *, active=None, dims=(), coordinates=None, source=None):
    """Reject physically invalid values on the declared consumed support.

    Temperature is Kelvin and q is specific humidity in kg/kg. These retain the
    existing analysis-domain conditions t>0 and q>=0; no empirical range, clipping,
    truth input or adaptive gain is introduced. NaNs keep the established missing
    terrain semantics. Infinities are not a terrain marker.
    """
    array = np.asarray(values)
    support = np.ones(array.shape, dtype=bool) if active is None else np.broadcast_to(
        np.asarray(active, dtype=bool), array.shape
    )
    invalid = support & np.isinf(array)
    rule = "infinite values are invalid"
    if variable in ("t", "q"):
        finite = np.isfinite(array)
        physical = np.zeros(array.shape, dtype=bool)
        if variable == "t":
            np.less_equal(array, 0, out=physical, where=finite)
            rule = "temperature must be > 0 K; infinities are invalid"
        else:
            np.less(array, 0, out=physical, where=finite)
            rule = "specific humidity must be >= 0 kg/kg; infinities are invalid"
        invalid |= support & physical
    if not invalid.any():
        return
    index = np.unravel_index(int(np.argmax(invalid)), array.shape)
    location = {}
    coordinates = {} if coordinates is None else coordinates
    for axis, position in enumerate(index):
        name = dims[axis] if axis < len(dims) else f"axis{axis}"
        coordinate = coordinates.get(name)
        location[name] = _coordinate_value(np.asarray(coordinate)[position]) if coordinate is not None else int(position)
    for name, coordinate in coordinates.items():
        if name not in location and np.asarray(coordinate).ndim == 0:
            location[name] = _coordinate_value(np.asarray(coordinate)[()])
    value = float(array[index])
    raise BackgroundPhysicsError(dict(
        schema="ddda.background_physics_failure.v1",
        variable=str(variable), rule=rule, invalid_count=int(np.count_nonzero(invalid)),
        first_value=value if np.isfinite(value) else str(value),
        first_location=location, source_path=str(source) if source is not None else None,
    ))


def validate_background_field(field, *, source=None):
    """Validate a physical-unit var/plev/lat/lon field before normalization.

    Load the same DataArray that the caller consumes so validation adds no second
    file read when the caller subsequently normalizes or loads it.
    """
    field.load()
    variables = set(str(v) for v in field["var"].values)
    for variable in ("u", "v", "q", "t", "z"):
        if variable not in variables:
            continue
        selected = field.sel(var=variable, drop=True)
        coordinates = {name: coord.values for name, coord in selected.coords.items()
                       if name in selected.dims or coord.ndim == 0}
        validate_background_values(variable, selected.values, dims=selected.dims,
                                   coordinates=coordinates, source=source)
