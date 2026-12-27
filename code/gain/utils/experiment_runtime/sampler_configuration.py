"""Resolve current stage defaults while preserving explicit frozen counts."""
from .guidance_policy import CANONICAL_K, SAMPLING_N1, SAMPLING_N2


def two_stage_counts(spec):
    counts = tuple(spec[name] for name in ("n1", "n2"))
    if any(type(value) is not int or value <= 0 for value in counts):
        raise ValueError("n1 and n2 must be positive integers")
    if "total_sampling_steps" in spec and (
        type(spec["total_sampling_steps"]) is not int
        or sum(counts) != spec["total_sampling_steps"]
    ):
        raise ValueError("stage counts must equal the declared total")
    return counts


def resolve_stage_counts(n1=None, n2=None):
    """Use 100+50 only for omitted stages; explicit historical counts stay exact."""
    return two_stage_counts({"n1": SAMPLING_N1 if n1 is None else n1,
                             "n2": SAMPLING_N2 if n2 is None else n2})


def validate_sde_noise_scale(scale=CANONICAL_K):
    """Validate a process-noise coefficient, independently of observation noise."""
    import math
    if isinstance(scale, bool):
        raise ValueError("SDE noise scale must be finite and nonnegative")
    try:
        scale = float(scale)
    except (TypeError, ValueError) as error:
        raise ValueError("SDE noise scale must be finite and nonnegative") from error
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("SDE noise scale must be finite and nonnegative")
    return scale


def sde_noise_coefficient(sde, scale=CANONICAL_K):
    """Return e(t)=k*g(t); k=1 keeps the exact historical e=None path."""
    scale = validate_sde_noise_scale(scale)
    if scale == 1.0:
        return None
    return lambda time: scale * sde.g(time)
