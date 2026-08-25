"""GPS file discovery, normalization, and gap detection."""

from __future__ import annotations

import base64
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SUPPORTED_SUFFIXES = {".h5", ".hdf5", ".csv", ".log", ".txt"}
GAP_COLUMNS = [
    "day",
    "source",
    "start_time",
    "end_time",
    "duration_seconds",
    "from_lat",
    "from_lon",
    "to_lat",
    "to_lon",
]


@dataclass(frozen=True)
class CatalogEntry:
    path: Path
    dates: tuple[str, ...]


def _filename_dates(name: str) -> tuple[str, ...]:
    """Extract ISO dates from common YYYY-MM-DD or MMDDYYYY file names."""
    results: list[str] = []
    for match in re.finditer(r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)", name):
        raw = "-".join(match.groups())
        try:
            results.append(datetime.strptime(raw, "%Y-%m-%d").date().isoformat())
        except ValueError:
            continue
    for match in re.finditer(r"(?<!\d)([01]\d)([0-3]\d)(20\d{2})(?!\d)", name):
        raw = "".join(match.groups())
        try:
            results.append(datetime.strptime(raw, "%m%d%Y").date().isoformat())
        except ValueError:
            continue
    return tuple(dict.fromkeys(results))


def scan_catalog(data_dir: Path) -> list[CatalogEntry]:
    """Find supported GPS files under *data_dir* without loading their contents."""
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.exists():
        return []
    entries = [
        CatalogEntry(path=path.resolve(), dates=_filename_dates(path.name))
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(entries, key=lambda entry: str(entry.path).lower())


def catalog_date_map(catalog: Iterable[CatalogEntry]) -> dict[str, list[Path]]:
    mapping: dict[str, list[Path]] = {}
    for entry in catalog:
        for day in entry.dates:
            mapping.setdefault(day, []).append(entry.path)
    return dict(sorted(mapping.items()))


def _read_hdf(path: Path) -> pd.DataFrame:
    with pd.HDFStore(path, mode="r") as store:
        keys = store.keys()
    if not keys:
        raise ValueError(f"The HDF5 file contains no readable datasets: {path.name}")
    return pd.read_hdf(path, key=keys[0])


def _read_text_log(path: Path) -> pd.DataFrame:
    names = [
        "ts",
        "lat",
        "lon",
        "alt",
        "track",
        "speed",
        "climb",
        "epx",
        "epy",
        "epv",
        "epd",
        "eps",
        "epc",
        "x",
        "y",
    ]
    return pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=names,
        na_values=["None", "none", "NA", "nan"],
        engine="python",
        on_bad_lines="skip",
    )


def _pick_column(frame: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    normalized = {str(column).strip().lower(): str(column) for column in frame.columns}
    for alias in aliases:
        if alias.lower() in normalized:
            return normalized[alias.lower()]
    return None


def _parse_timestamp(values: pd.Series, timezone: str) -> pd.Series:
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return pd.to_datetime(values, errors="coerce").dt.tz_convert(timezone).dt.tz_localize(None)
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        # Existing HDF5 indices in this workspace already contain local wall time.
        return pd.to_datetime(values, errors="coerce")

    numeric = pd.to_numeric(values, errors="coerce")
    numeric_share = float(numeric.notna().mean()) if len(values) else 0.0
    if numeric_share > 0.8:
        magnitude = float(numeric.dropna().abs().median()) if numeric.notna().any() else 0.0
        unit = "ns" if magnitude > 1e16 else "ms" if magnitude > 1e11 else "s"
        parsed = pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
        return parsed.dt.tz_convert(timezone).dt.tz_localize(None)

    parsed = pd.to_datetime(values, errors="coerce")
    try:
        if parsed.dt.tz is not None:
            parsed = parsed.dt.tz_convert(timezone).dt.tz_localize(None)
    except (AttributeError, TypeError):
        pass
    return parsed


def normalize_gps_frame(
    raw: pd.DataFrame,
    source: str,
    timezone: str = "America/New_York",
) -> pd.DataFrame:
    """Convert supported column spellings to the viewer's canonical schema."""
    frame = raw.copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        index_name = frame.index.name or "ts"
        frame = frame.reset_index().rename(columns={index_name: "ts"})
    elif not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()

    time_column = _pick_column(
        frame,
        ["ts", "timestamp", "time", "datetime", "date_time", "gpsTimeAsUnixTimeInS", "gpstime"],
    )
    lat_column = _pick_column(frame, ["lat", "latitude", "lats", "gpslat"])
    lon_column = _pick_column(frame, ["lon", "longitude", "long", "lons", "gpslon"])
    speed_column = _pick_column(frame, ["speed", "speedsInMps", "gpsspeed", "velocity"])
    heading_column = _pick_column(frame, ["heading", "track", "bearing", "bearings", "course"])
    altitude_column = _pick_column(frame, ["alt", "altitude", "alts"])

    if not time_column or not lat_column or not lon_column:
        raise ValueError(
            f"{source} is missing required fields. Time, latitude, and longitude are required."
        )

    normalized = pd.DataFrame(
        {
            "ts": _parse_timestamp(frame[time_column], timezone),
            "lat": pd.to_numeric(frame[lat_column], errors="coerce"),
            "lon": pd.to_numeric(frame[lon_column], errors="coerce"),
            "speed": (
                pd.to_numeric(frame[speed_column], errors="coerce")
                if speed_column
                else np.nan
            ),
            "heading": (
                pd.to_numeric(frame[heading_column], errors="coerce")
                if heading_column
                else np.nan
            ),
            "altitude": (
                pd.to_numeric(frame[altitude_column], errors="coerce")
                if altitude_column
                else np.nan
            ),
        }
    )
    normalized["source"] = source
    valid = (
        normalized["ts"].notna()
        & np.isfinite(normalized["lat"])
        & np.isfinite(normalized["lon"])
        & normalized["lat"].between(-90, 90)
        & normalized["lon"].between(-180, 180)
    )
    normalized = normalized.loc[valid].copy()
    normalized = normalized.sort_values("ts").drop_duplicates(["source", "ts"], keep="last")
    normalized["day"] = normalized["ts"].dt.date.astype(str)
    return normalized.reset_index(drop=True)


def read_gps_file(path: Path, timezone: str = "America/New_York") -> pd.DataFrame:
    path = Path(path).expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        raw = _read_hdf(path)
    elif suffix == ".csv":
        raw = pd.read_csv(path)
    elif suffix in {".log", ".txt"}:
        raw = _read_text_log(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return normalize_gps_frame(raw, source=path.name, timezone=timezone)


def read_uploaded_file(
    filename: str,
    contents: str,
    timezone: str = "America/New_York",
) -> pd.DataFrame:
    """Decode one Dash upload and pass it through the normal file readers."""
    if not filename or not contents:
        raise ValueError("No uploaded file was received.")
    _, _, encoded = contents.partition(",")
    payload = base64.b64decode(encoded)
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix}")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(payload)
            temporary_path = Path(handle.name)
        frame = read_gps_file(temporary_path, timezone=timezone)
        frame["source"] = filename
        return frame
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def read_gps_files(
    paths: Iterable[Path],
    selected_dates: Iterable[str] | None = None,
    timezone: str = "America/New_York",
) -> pd.DataFrame:
    frames = [read_gps_file(path, timezone=timezone) for path in dict.fromkeys(paths)]
    if not frames:
        return pd.DataFrame(columns=["ts", "lat", "lon", "speed", "heading", "altitude", "source", "day"])
    result = pd.concat(frames, ignore_index=True).sort_values(["ts", "source"])
    if selected_dates:
        wanted = set(selected_dates)
        result = result[result["day"].isin(wanted)]
    return result.reset_index(drop=True)


def detect_gaps(frame: pd.DataFrame, threshold_seconds: float = 60.0) -> pd.DataFrame:
    """Find per-source observation gaps without treating day boundaries as gaps."""
    gaps: list[dict[str, object]] = []
    if frame.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)
    for (day, source), group in frame.groupby(["day", "source"], sort=True):
        group = group.sort_values("ts").reset_index(drop=True)
        deltas = group["ts"].diff().dt.total_seconds()
        for index in np.flatnonzero(deltas.to_numpy() > threshold_seconds):
            before = group.iloc[index - 1]
            after = group.iloc[index]
            gaps.append(
                {
                    "day": day,
                    "source": source,
                    "start_time": before["ts"],
                    "end_time": after["ts"],
                    "duration_seconds": float(deltas.iloc[index]),
                    "from_lat": float(before["lat"]),
                    "from_lon": float(before["lon"]),
                    "to_lat": float(after["lat"]),
                    "to_lon": float(after["lon"]),
                }
            )
    return pd.DataFrame(gaps, columns=GAP_COLUMNS)


def detect_global_gaps(frame: pd.DataFrame, threshold_seconds: float = 60.0) -> pd.DataFrame:
    """Find intervals where no selected source has any GPS observation."""
    if frame.empty:
        return pd.DataFrame(columns=["day", "start_time", "end_time", "duration_seconds"])
    rows: list[dict[str, object]] = []
    for day, group in frame.groupby("day", sort=True):
        times = pd.Series(pd.DatetimeIndex(group["ts"].drop_duplicates()).sort_values())
        deltas = times.diff().dt.total_seconds()
        for index in np.flatnonzero(deltas.to_numpy() > threshold_seconds):
            rows.append(
                {
                    "day": day,
                    "start_time": times.iloc[index - 1],
                    "end_time": times.iloc[index],
                    "duration_seconds": float(deltas.iloc[index]),
                }
            )
    return pd.DataFrame(rows)
