from typing import Any, Union
from pathlib import Path
import numpy as np

def resolve_era5_daily_path(root: Union[str, Path], valid_time: Any) -> Path:
    """Resolve the two supported layouts for an ERA5 daily pressure file."""
    timestamp = np.datetime64(valid_time, "h")
    day = str(timestamp.astype("datetime64[D]")).replace("-", "")
    year = day[:4]
    root = Path(root)
    candidates = (root / f"{day}.nc", root / year / f"{day}.nc")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"missing ERA5 daily pressure file for {day}: "
        + ", ".join(str(candidate) for candidate in candidates)
    )
