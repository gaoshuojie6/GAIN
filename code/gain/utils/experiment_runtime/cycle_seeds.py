"""Spec-bound posterior RNG admission; no implicit repeated-seed fallback."""
from collections.abc import Mapping
from datetime import datetime, timezone


def _member_count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError("declared member_count must be an integer >=2")
    return value


def validate_member_paths(paths, member_count):
    member_count = _member_count(member_count)
    rows = list(paths)
    if len(rows) != member_count or len({str(p) for p in rows}) != member_count:
        raise ValueError("member paths must match the declared count and be unique")
    return rows


def _seed_row(seeds, member_count):
    if not isinstance(seeds, (list, tuple)) or len(seeds) != member_count:
        raise ValueError("member seeds must match member_count")
    if any(isinstance(seed, bool) or not isinstance(seed, int)
           or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("invalid member seeds")
    if len(set(seeds)) != member_count:
        raise ValueError("seeds must differ between members")
    return tuple(seeds)


def posterior_member_seeds(spec, valid_hour):
    """Validate the whole frozen schedule before returning one update's seeds.

    Only a literal boolean True enables the separately declared historical
    fixed-seed exception. Even that exception retains clock/type/range checks.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("cycling seed spec must be a mapping")
    n = _member_count(spec.get("member_count"))
    window = spec.get("window_hours")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window_hours must be a positive integer")
    if isinstance(valid_hour, bool) or not isinstance(valid_hour, int):
        raise ValueError("valid hour must be an integer")
    if not 1 <= valid_hour <= window:
        raise ValueError("hour outside frozen schedule")
    replay = spec.get("historical_repeated_seed_replay", False)
    if type(replay) is not bool:
        raise ValueError("historical_repeated_seed_replay must be a boolean")
    schedule = spec.get("posterior_seed_schedule")
    if schedule is None:
        if replay is not True:
            raise ValueError("new cycling runs require a frozen per-update seed schedule")
        return _seed_row(spec.get("posterior_member_seeds"), n)
    if not isinstance(schedule, Mapping) or set(schedule) != {str(h) for h in range(1, window + 1)}:
        raise ValueError("schedule must cover every declared valid hour")
    used = set()
    for hour in range(1, window + 1):
        seeds = _seed_row(schedule[str(hour)], n)
        if used.intersection(seeds):
            raise ValueError("seeds must differ between members and valid hours")
        used.update(seeds)
    return tuple(schedule[str(valid_hour)])
