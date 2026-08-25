from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd

from gps_viewer.data import (
    catalog_date_map,
    detect_gaps,
    detect_global_gaps,
    normalize_gps_frame,
    read_gps_file,
    read_uploaded_file,
    scan_catalog,
)


def test_normalize_csv_aliases_and_localize_epoch() -> None:
    raw = pd.DataFrame(
        {
            "gpsTimeAsUnixTimeInS": [1563201351, 1563201352],
            "lats": [40.1, 40.2],
            "lons": [-86.1, -86.2],
            "speedsInMps": [1.0, 2.0],
        }
    )
    result = normalize_gps_frame(raw, "sample.csv")
    assert list(result.columns) == [
        "ts",
        "lat",
        "lon",
        "speed",
        "heading",
        "altitude",
        "source",
        "day",
    ]
    assert result.iloc[0]["ts"] == pd.Timestamp("2019-07-15 10:35:51")
    assert result.iloc[0]["day"] == "2019-07-15"


def test_naive_datetime_is_not_shifted() -> None:
    raw = pd.DataFrame(
        {
            "ts": pd.to_datetime(["2019-07-15 10:35:51"]),
            "lat": [40.0],
            "lon": [-86.0],
        }
    )
    result = normalize_gps_frame(raw, "sample.h5")
    assert result.iloc[0]["ts"] == pd.Timestamp("2019-07-15 10:35:51")


def test_log_reader_and_gap_detection(tmp_path: Path) -> None:
    path = tmp_path / "machine-07152019-gps.log"
    path.write_text(
        "1563201351 40.0 -86.0 250 10 1\n"
        "1563201352 40.1 -86.1 250 10 1\n"
        "1563201472 40.2 -86.2 250 10 1\n",
        encoding="utf-8",
    )
    frame = read_gps_file(path)
    gaps = detect_gaps(frame, threshold_seconds=60)
    global_gaps = detect_global_gaps(frame, threshold_seconds=60)
    assert len(frame) == 3
    assert len(gaps) == 1
    assert gaps.iloc[0]["duration_seconds"] == 120
    assert len(global_gaps) == 1


def test_catalog_maps_filename_date(tmp_path: Path) -> None:
    (tmp_path / "aawh-6088-07152019-gps.csv").write_text(
        "timestamp,lat,lon\n1,1,1\n", encoding="utf-8"
    )
    mapping = catalog_date_map(scan_catalog(tmp_path))
    assert list(mapping) == ["2019-07-15"]


def test_uploaded_csv(tmp_path: Path) -> None:
    csv_bytes = b"timestamp,lat,lon\n1563201351,40.0,-86.0\n"
    contents = "data:text/csv;base64," + base64.b64encode(csv_bytes).decode("ascii")
    frame = read_uploaded_file("upload.csv", contents)
    assert len(frame) == 1
    assert frame.iloc[0]["source"] == "upload.csv"
