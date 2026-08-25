"""Plotly figures used by the viewer."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .data import detect_gaps


DAY_COLORS = [
    "#2563eb",
    "#16a34a",
    "#9333ea",
    "#dc2626",
    "#0891b2",
    "#ca8a04",
    "#db2777",
    "#4f46e5",
]
GAP_COLOR = "#f59e0b"
CURRENT_POSITION_COLOR = "#ef4444"
SATELLITE_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)


def empty_figure(message: str = "Select GPS data to begin") -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16, "color": "#64748b"},
    )
    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="#f8fafc",
        plot_bgcolor="#f8fafc",
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return figure


def _sample(group: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(group) <= limit:
        return group
    positions = np.unique(np.linspace(0, len(group) - 1, limit, dtype=int))
    return group.iloc[positions]


def _map_view(frame: pd.DataFrame) -> tuple[dict[str, float], float]:
    center_lat = float((frame["lat"].min() + frame["lat"].max()) / 2)
    center_lon = float((frame["lon"].min() + frame["lon"].max()) / 2)
    lat_span = max(float(frame["lat"].max() - frame["lat"].min()), 1e-5)
    lon_span = max(float(frame["lon"].max() - frame["lon"].min()), 1e-5)
    lon_scale = max(math.cos(math.radians(center_lat)), 0.2)
    span = max(lon_span, lat_span / lon_scale)
    zoom = max(2.0, min(18.0, math.log2(360.0 / span) - 1.7))
    return {"lat": center_lat, "lon": center_lon}, zoom


def _segments(group: pd.DataFrame, threshold_seconds: float) -> Iterable[pd.DataFrame]:
    ordered = group.sort_values("ts").copy()
    segment_id = ordered["ts"].diff().dt.total_seconds().gt(threshold_seconds).cumsum()
    for _, segment in ordered.groupby(segment_id, sort=True):
        yield segment


def _hover_text(group: pd.DataFrame) -> list[str]:
    speed = group["speed"].map(lambda value: "—" if pd.isna(value) else f"{value:.2f} m/s")
    return [
        f"{source}<br>{ts:%Y-%m-%d %H:%M:%S}<br>Speed {speed_value}<br>"
        f"{lat:.6f}, {lon:.6f}"
        for source, ts, speed_value, lat, lon in zip(
            group["source"], group["ts"], speed, group["lat"], group["lon"]
        )
    ]


def _add_gap_traces(figure: go.Figure, gaps: pd.DataFrame) -> None:
    if gaps.empty:
        return
    dash_lats: list[float | None] = []
    dash_lons: list[float | None] = []
    dash_text: list[str | None] = []
    endpoint_lats: list[float] = []
    endpoint_lons: list[float] = []
    endpoint_text: list[str] = []
    for gap in gaps.itertuples(index=False):
        label = (
            f"Data gap<br>{gap.start_time:%Y-%m-%d %H:%M:%S} → "
            f"{gap.end_time:%Y-%m-%d %H:%M:%S}<br>Duration {format_duration(gap.duration_seconds)}"
        )
        pieces = 14
        for piece in range(0, pieces, 2):
            for fraction in (piece / pieces, min((piece + 1) / pieces, 1.0)):
                dash_lats.append(gap.from_lat + (gap.to_lat - gap.from_lat) * fraction)
                dash_lons.append(gap.from_lon + (gap.to_lon - gap.from_lon) * fraction)
                dash_text.append(label)
            dash_lats.append(None)
            dash_lons.append(None)
            dash_text.append(None)
        endpoint_lats.extend([gap.from_lat, gap.to_lat])
        endpoint_lons.extend([gap.from_lon, gap.to_lon])
        endpoint_text.extend([label, label])

    figure.add_trace(
        go.Scattermapbox(
            lat=dash_lats,
            lon=dash_lons,
            mode="lines",
            line={"width": 3, "color": GAP_COLOR},
            text=dash_text,
            hovertemplate="%{text}<extra></extra>",
            name="Data gap (not a measured path)",
            legendgroup="gaps",
        )
    )
    figure.add_trace(
        go.Scattermapbox(
            lat=endpoint_lats,
            lon=endpoint_lons,
            mode="markers",
            marker={"size": 9, "color": GAP_COLOR, "symbol": "circle"},
            text=endpoint_text,
            hovertemplate="%{text}<extra></extra>",
            name="Gap endpoints",
            legendgroup="gaps",
            showlegend=False,
        )
    )


def apply_basemap(figure: go.Figure, basemap: str = "street") -> go.Figure:
    """Apply a token-free street or satellite basemap to a map figure."""
    if basemap == "satellite":
        figure.update_layout(
            mapbox={
                "style": "white-bg",
                "layers": [
                    {
                        "below": "traces",
                        "sourcetype": "raster",
                        "source": [SATELLITE_TILES],
                        "sourceattribution": "Esri World Imagery",
                    }
                ],
            }
        )
    else:
        figure.update_layout(mapbox={"style": "open-street-map", "layers": []})
    return figure


def _map_layout(
    figure: go.Figure,
    frame: pd.DataFrame,
    uirevision: str,
    basemap: str = "street",
) -> None:
    center, zoom = _map_view(frame)
    figure.update_layout(
        mapbox={"style": "open-street-map", "center": center, "zoom": zoom},
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 0.01,
            "xanchor": "left",
            "x": 0.01,
            "bgcolor": "rgba(255,255,255,0.86)",
        },
        hovermode="closest",
        uirevision=uirevision,
    )
    apply_basemap(figure, basemap)


def apply_map_relayout(figure: go.Figure, relayout_data: dict | None) -> go.Figure:
    """Reapply the user's current Mapbox view after a playback frame refresh."""
    if not relayout_data:
        return figure
    updates: dict[str, object] = {}
    center = relayout_data.get("mapbox.center")
    if isinstance(center, dict) and "lat" in center and "lon" in center:
        updates["center"] = {"lat": center["lat"], "lon": center["lon"]}
    else:
        latitude = relayout_data.get("mapbox.center.lat")
        longitude = relayout_data.get("mapbox.center.lon")
        if latitude is not None and longitude is not None:
            updates["center"] = {"lat": latitude, "lon": longitude}
    for property_name in ("zoom", "bearing", "pitch"):
        value = relayout_data.get(f"mapbox.{property_name}")
        if value is not None:
            updates[property_name] = value
    if updates:
        figure.update_layout(mapbox=updates)
    return figure


def build_static_map(
    frame: pd.DataFrame,
    threshold_seconds: float = 60.0,
    points_per_day: int = 5000,
    basemap: str = "street",
) -> go.Figure:
    if frame.empty:
        return empty_figure()
    figure = go.Figure()
    day_colors = {day: DAY_COLORS[index % len(DAY_COLORS)] for index, day in enumerate(sorted(frame["day"].unique()))}
    shown_days: set[str] = set()
    for (day, source), group in frame.groupby(["day", "source"], sort=True):
        color = day_colors[day]
        source_budget = max(200, points_per_day // max(1, frame[frame["day"] == day]["source"].nunique()))
        for segment in _segments(group, threshold_seconds):
            sampled = _sample(segment, source_budget)
            figure.add_trace(
                go.Scattermapbox(
                    lat=sampled["lat"],
                    lon=sampled["lon"],
                    mode="lines",
                    line={"width": 3, "color": color},
                    text=_hover_text(sampled),
                    hovertemplate="%{text}<extra></extra>",
                    name=day,
                    legendgroup=day,
                    showlegend=day not in shown_days,
                )
            )
            shown_days.add(day)
    _add_gap_traces(figure, detect_gaps(frame, threshold_seconds))
    _map_layout(figure, frame, uirevision="static-map", basemap=basemap)
    return figure


def build_playback_map(
    frame: pd.DataFrame,
    current_time: pd.Timestamp,
    threshold_seconds: float = 60.0,
    basemap: str = "street",
) -> go.Figure:
    if frame.empty:
        return empty_figure("No GPS data are available for this date")
    figure = go.Figure()
    sources = sorted(frame["source"].unique())
    source_colors = {source: DAY_COLORS[index % len(DAY_COLORS)] for index, source in enumerate(sources)}

    for (source, group) in frame.groupby("source", sort=True):
        for segment in _segments(group, threshold_seconds):
            sampled = _sample(segment, 2500)
            figure.add_trace(
                go.Scattermapbox(
                    lat=sampled["lat"],
                    lon=sampled["lon"],
                    mode="lines",
                    line={"width": 2, "color": "#94a3b8"},
                    opacity=0.35,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        traveled = group[group["ts"] <= current_time]
        for segment in _segments(traveled, threshold_seconds):
            sampled = _sample(segment, 4000)
            figure.add_trace(
                go.Scattermapbox(
                    lat=sampled["lat"],
                    lon=sampled["lon"],
                    mode="lines",
                    line={"width": 4, "color": source_colors[source]},
                    text=_hover_text(sampled),
                    hovertemplate="%{text}<extra></extra>",
                    name=source,
                    legendgroup=source,
                    showlegend=False,
                )
            )
        if not traveled.empty:
            current = traveled.iloc[-1]
            figure.add_trace(
                go.Scattermapbox(
                    lat=[current["lat"]],
                    lon=[current["lon"]],
                    mode="markers",
                    marker={"size": 15, "color": CURRENT_POSITION_COLOR},
                    text=[
                        f"{source}<br>{current['ts']:%Y-%m-%d %H:%M:%S}<br>Current position"
                    ],
                    hovertemplate="%{text}<extra></extra>",
                    name=source,
                    legendgroup=source,
                    showlegend=True,
                )
            )

    _add_gap_traces(figure, detect_gaps(frame, threshold_seconds))
    _map_layout(
        figure,
        frame,
        uirevision=f"playback-{frame['day'].iloc[0]}",
        basemap=basemap,
    )
    return figure


def calculate_track_speed(
    frame: pd.DataFrame,
    threshold_seconds: float = 60.0,
    maximum_speed_mps: float = 60.0,
) -> pd.DataFrame:
    """Calculate point-to-point speed while excluding gaps and implausible jumps."""
    calculated = frame.copy()
    calculated["calculated_speed_mps"] = np.nan
    earth_radius_m = 6_371_008.8

    for (_, _), group in calculated.groupby(["day", "source"], sort=False):
        ordered = group.sort_values("ts")
        elapsed = ordered["ts"].diff().dt.total_seconds().to_numpy(dtype=float)
        latitudes = np.radians(ordered["lat"].to_numpy(dtype=float))
        longitudes = np.radians(ordered["lon"].to_numpy(dtype=float))
        delta_lat = np.diff(latitudes, prepend=np.nan)
        delta_lon = np.diff(longitudes, prepend=np.nan)
        haversine = (
            np.sin(delta_lat / 2) ** 2
            + np.cos(np.roll(latitudes, 1))
            * np.cos(latitudes)
            * np.sin(delta_lon / 2) ** 2
        )
        haversine[0] = np.nan
        distance = 2 * earth_radius_m * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
        speed = np.divide(
            distance,
            elapsed,
            out=np.full_like(distance, np.nan),
            where=(elapsed > 0) & (elapsed <= threshold_seconds),
        )
        speed[(speed < 0) | (speed > maximum_speed_mps)] = np.nan
        calculated.loc[ordered.index, "calculated_speed_mps"] = speed
    return calculated


def build_speed_heatmap(
    frame: pd.DataFrame,
    threshold_seconds: float = 60.0,
    points_per_day: int = 3500,
    basemap: str = "street",
) -> go.Figure:
    """Build a GPS track colored by point-to-point calculated speed."""
    if frame.empty:
        return empty_figure("Load GPS data to calculate speed")

    calculated = calculate_track_speed(frame, threshold_seconds)
    valid = calculated.dropna(subset=["calculated_speed_mps"])
    if valid.empty:
        return empty_figure("Not enough consecutive GPS points to calculate speed")

    figure = go.Figure()
    for (_, _), group in frame.groupby(["day", "source"], sort=True):
        for segment in _segments(group, threshold_seconds):
            sampled_line = _sample(segment, max(300, points_per_day // 2))
            figure.add_trace(
                go.Scattermapbox(
                    lat=sampled_line["lat"],
                    lon=sampled_line["lon"],
                    mode="lines",
                    line={"width": 2, "color": "#64748b"},
                    opacity=0.28,
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    sampled_groups = [
        _sample(group.sort_values("ts"), points_per_day)
        for _, group in valid.groupby("day", sort=True)
    ]
    sampled = pd.concat(sampled_groups, ignore_index=True)
    speeds = sampled["calculated_speed_mps"].to_numpy(dtype=float)
    upper = max(1.0, float(np.nanpercentile(valid["calculated_speed_mps"], 98)))
    hover = [
        f"{source}<br>{timestamp:%Y-%m-%d %H:%M:%S}<br>"
        f"Calculated speed {speed:.2f} m/s ({speed * 3.6:.1f} km/h)"
        for source, timestamp, speed in zip(
            sampled["source"], sampled["ts"], sampled["calculated_speed_mps"]
        )
    ]
    figure.add_trace(
        go.Scattermapbox(
            lat=sampled["lat"],
            lon=sampled["lon"],
            mode="markers",
            marker={
                "size": 7,
                "color": speeds,
                "colorscale": "Turbo",
                "cmin": 0,
                "cmax": upper,
                "colorbar": {"title": "m/s", "thickness": 14},
            },
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            name="Calculated speed",
            showlegend=False,
        )
    )
    _map_layout(figure, frame, uirevision="speed-map", basemap=basemap)
    return figure


def build_gap_timeline(
    frame: pd.DataFrame,
    threshold_seconds: float = 60.0,
) -> go.Figure:
    if frame.empty:
        return empty_figure()
    figure = go.Figure()
    legend_observed = True
    lanes: list[str] = []
    for (day, source), group in frame.groupby(["day", "source"], sort=True):
        lane = day if frame[frame["day"] == day]["source"].nunique() == 1 else f"{day} · {source}"
        lanes.append(lane)
        for segment in _segments(group, threshold_seconds):
            figure.add_trace(
                go.Scatter(
                    x=[segment["ts"].iloc[0], segment["ts"].iloc[-1]],
                    y=[lane, lane],
                    mode="lines",
                    line={"width": 9, "color": "#2563eb"},
                    name="GPS data available",
                    legendgroup="observed",
                    showlegend=legend_observed,
                    hovertemplate=(
                        f"{lane}<br>{segment['ts'].iloc[0]:%H:%M:%S} → "
                        f"{segment['ts'].iloc[-1]:%H:%M:%S}<extra></extra>"
                    ),
                )
            )
            legend_observed = False

    gaps = detect_gaps(frame, threshold_seconds)
    for index, gap in enumerate(gaps.itertuples(index=False)):
        lane = gap.day if frame[frame["day"] == gap.day]["source"].nunique() == 1 else f"{gap.day} · {gap.source}"
        figure.add_trace(
            go.Scatter(
                x=[gap.start_time, gap.end_time],
                y=[lane, lane],
                mode="lines+markers",
                line={"width": 11, "color": GAP_COLOR},
                marker={"size": 7, "color": GAP_COLOR},
                name="Data gap",
                legendgroup="gaps",
                showlegend=index == 0,
                hovertemplate=(
                    f"Data gap<br>{gap.start_time:%Y-%m-%d %H:%M:%S} → "
                    f"{gap.end_time:%Y-%m-%d %H:%M:%S}<br>"
                    f"Duration {format_duration(gap.duration_seconds)}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        height=max(170, min(360, 105 + 34 * len(set(lanes)))),
        margin={"l": 15, "r": 15, "t": 10, "b": 35},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis={"title": None, "showgrid": True, "gridcolor": "#e2e8f0"},
        yaxis={"title": None, "categoryorder": "array", "categoryarray": list(reversed(lanes))},
        legend={"orientation": "h", "y": 1.08, "x": 0},
        hovermode="closest",
    )
    return figure


def format_duration(seconds: float) -> str:
    seconds = int(round(float(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
