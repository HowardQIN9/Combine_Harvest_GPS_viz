from __future__ import annotations

import pandas as pd

from gps_viewer.data import normalize_gps_frame
from gps_viewer.figures import (
    CURRENT_POSITION_COLOR,
    SPEED_BIN_COLORS,
    SPEED_SCALE_MAX_MPS,
    apply_map_relayout,
    build_speed_heatmap,
    build_gap_timeline,
    build_playback_map,
    build_static_map,
    calculate_track_speed,
)


def sample_frame() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "ts": pd.to_datetime(
                [
                    "2019-07-15 10:00:00",
                    "2019-07-15 10:00:01",
                    "2019-07-15 10:03:00",
                    "2019-07-16 10:00:00",
                    "2019-07-16 10:00:01",
                ]
            ),
            "lat": [40.0, 40.01, 40.02, 41.0, 41.01],
            "lon": [-86.0, -86.01, -86.02, -87.0, -87.01],
        }
    )
    return normalize_gps_frame(raw, "sample.h5")


def test_static_map_has_two_days_and_gap_annotation() -> None:
    figure = build_static_map(sample_frame(), threshold_seconds=60)
    names = [trace.name for trace in figure.data]
    assert "2019-07-15" in names
    assert "2019-07-16" in names
    assert "Data gap (not a measured path)" in names


def test_timeline_marks_gap() -> None:
    figure = build_gap_timeline(sample_frame(), threshold_seconds=60)
    assert any(trace.name == "Data gap" for trace in figure.data)


def test_playback_map_stops_at_current_time() -> None:
    frame = sample_frame()
    day = frame[frame["day"] == "2019-07-15"]
    figure = build_playback_map(day, pd.Timestamp("2019-07-15 10:00:01"), 60)
    current_traces = [trace for trace in figure.data if trace.showlegend]
    assert any(trace.name == "sample.h5" for trace in current_traces)
    assert all(trace.marker.color == CURRENT_POSITION_COLOR for trace in current_traces)


def test_playback_uses_stable_red_to_green_speed_traces() -> None:
    day = sample_frame().query("day == '2019-07-15'")
    early = build_playback_map(day, pd.Timestamp("2019-07-15 10:00:01"), 60)
    late = build_playback_map(day, pd.Timestamp("2019-07-15 10:03:00"), 60)
    assert len(early.data) == len(late.data)
    roles = [trace.meta.get("role") for trace in late.data if isinstance(trace.meta, dict)]
    assert roles[0] == "background"
    assert roles[1 : 1 + len(SPEED_BIN_COLORS)] == ["speed-bin"] * len(SPEED_BIN_COLORS)
    assert roles[1 + len(SPEED_BIN_COLORS)] == "current"
    assert "speed-scale" in roles

    speed_traces = [
        trace
        for trace in late.data
        if isinstance(trace.meta, dict) and trace.meta.get("role") == "speed-bin"
    ]
    assert speed_traces[0].line.color == "#a50026"
    assert speed_traces[-1].line.color == "#006837"
    scale_trace = next(
        trace
        for trace in late.data
        if isinstance(trace.meta, dict) and trace.meta.get("role") == "speed-scale"
    )
    assert scale_trace.marker.cmin == 0
    assert scale_trace.marker.cmax == SPEED_SCALE_MAX_MPS


def test_satellite_basemap_uses_raster_tiles() -> None:
    figure = build_static_map(sample_frame(), threshold_seconds=60, basemap="satellite")
    assert figure.layout.mapbox.style == "white-bg"
    assert len(figure.layout.mapbox.layers) == 1


def test_speed_heatmap_calculates_speed_and_excludes_long_gaps() -> None:
    raw = pd.DataFrame(
        {
            "ts": pd.to_datetime(
                [
                    "2019-07-15 10:00:00",
                    "2019-07-15 10:00:01",
                    "2019-07-15 10:02:00",
                ]
            ),
            "lat": [40.0, 40.00001, 40.00002],
            "lon": [-86.0, -86.00001, -86.00002],
        }
    )
    frame = normalize_gps_frame(raw, "speed.h5")
    calculated = calculate_track_speed(frame, threshold_seconds=60)
    assert calculated["calculated_speed_mps"].notna().sum() == 1
    figure = build_speed_heatmap(frame, threshold_seconds=60)
    speed_trace = next(trace for trace in figure.data if trace.name == "Calculated speed")
    assert speed_trace.marker.cmin == 0
    assert speed_trace.marker.cmax == SPEED_SCALE_MAX_MPS


def test_playback_map_reapplies_user_zoom_and_center() -> None:
    day = sample_frame().query("day == '2019-07-15'")
    figure = build_playback_map(day, pd.Timestamp("2019-07-15 10:00:01"), 60)
    apply_map_relayout(
        figure,
        {
            "mapbox.center": {"lat": 40.123, "lon": -86.456},
            "mapbox.zoom": 16.5,
            "mapbox.bearing": 12,
            "mapbox.pitch": 20,
        },
    )
    assert figure.layout.mapbox.center.lat == 40.123
    assert figure.layout.mapbox.center.lon == -86.456
    assert figure.layout.mapbox.zoom == 16.5
