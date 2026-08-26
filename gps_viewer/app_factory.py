"""Dash application factory for the local GPS viewer."""

from __future__ import annotations

import os
import uuid
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update

from .data import (
    catalog_date_map,
    detect_gaps,
    detect_global_gaps,
    read_gps_files,
    read_uploaded_file,
    scan_catalog,
)
from .figures import (
    apply_map_relayout,
    build_gap_timeline,
    build_playback_map,
    build_speed_heatmap,
    build_static_map,
    calculate_track_speed,
    empty_figure,
    format_duration,
    playback_trace_updates,
)


GAP_THRESHOLD_SECONDS = 60.0
PLAYBACK_INTERVAL_MS = 500
MAP_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


class DatasetCache:
    """Small in-process cache; sufficient for a single-user local app."""

    def __init__(self, limit: int = 8) -> None:
        self.limit = limit
        self._items: OrderedDict[str, pd.DataFrame] = OrderedDict()

    def put(self, frame: pd.DataFrame) -> str:
        key = uuid.uuid4().hex
        self._items[key] = frame
        while len(self._items) > self.limit:
            self._items.popitem(last=False)
        return key

    def get(self, key: str | None) -> pd.DataFrame | None:
        if not key or key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]


def _summary_cards(frame: pd.DataFrame, gap_count: int) -> list[html.Div]:
    duration = (frame["ts"].max() - frame["ts"].min()).total_seconds()
    values = [
        ("Days", f"{frame['day'].nunique()}"),
        ("GPS points", f"{len(frame):,}"),
        ("Time range", f"{frame['ts'].min():%m-%d %H:%M} — {frame['ts'].max():%m-%d %H:%M}"),
        ("Long gaps", f"{gap_count}"),
        ("Total span", format_duration(duration)),
    ]
    return [
        html.Div([html.Span(label, className="stat-label"), html.Strong(value)], className="stat")
        for label, value in values
    ]


def _slider_marks(start: pd.Timestamp, end: pd.Timestamp) -> dict[int, str]:
    duration = max(0, int((end - start).total_seconds()))
    if duration == 0:
        return {0: start.strftime("%H:%M:%S")}
    positions = sorted(set([0, duration // 2, duration]))
    return {
        position: (start + pd.Timedelta(seconds=position)).strftime("%H:%M:%S")
        for position in positions
    }


def _manual_scrub_started(
    drag_position: float | None,
    committed_position: float | None,
    timer_disabled: bool,
) -> bool:
    """Distinguish a real pointer drag from Slider value synchronization."""
    if timer_disabled or drag_position is None or committed_position is None:
        return False
    return abs(float(drag_position) - float(committed_position)) >= 0.5


def _day_options(frame: pd.DataFrame, all_days: list[str] | None = None) -> list[dict[str, str]]:
    """Add each loaded day's full time span to dropdown labels."""
    spans = {
        str(day): format_duration((group["ts"].max() - group["ts"].min()).total_seconds())
        for day, group in frame.groupby("day", sort=True)
    }
    days = all_days if all_days is not None else sorted(spans)
    return [
        {
            "label": f"{day} · {spans[day]}" if day in spans else day,
            "value": day,
        }
        for day in days
    ]


def create_app(data_dir: Path | str | None = None) -> Dash:
    project_root = Path(__file__).resolve().parents[2]
    default_data_dir = project_root / "isoblue_6088_full" / "gps"
    resolved_data_dir = Path(data_dir or os.environ.get("GPS_VIEWER_DATA_DIR", default_data_dir)).resolve()
    timezone = os.environ.get("GPS_VIEWER_TIMEZONE", "America/New_York")
    catalog = scan_catalog(resolved_data_dir)
    date_map = catalog_date_map(catalog)
    cache = DatasetCache()

    available_dates = sorted(date_map)
    preferred_day = "2019-07-15" if "2019-07-15" in date_map else (available_dates[0] if available_dates else None)
    # Start with the complete multi-day overview. Playback still requires the
    # user to choose one day, so cross-day gaps are never replayed as movement.
    default_dates = available_dates
    default_file = None
    if preferred_day and date_map.get(preferred_day):
        default_file = str(date_map[preferred_day][0])
    elif catalog:
        default_file = str(catalog[0].path)

    app = Dash(
        __name__,
        title="GPS Viewer",
        assets_folder=str(Path(__file__).resolve().parents[1] / "assets"),
        suppress_callback_exceptions=True,
    )
    app.layout = html.Div(
        className="app-shell",
        children=[
            dcc.Store(id="dataset-key"),
            dcc.Store(id="playback-map-view"),
            dcc.Interval(id="playback-timer", interval=PLAYBACK_INTERVAL_MS, disabled=True),
            html.Header(
                [
                    html.Div([html.H1("GPS Viewer"), html.P("Multi-day track overview and single-day playback")]),
                    html.Div(f"Data directory: {resolved_data_dir}", className="data-directory"),
                ],
                className="app-header",
            ),
            html.Section(
                className="control-bar",
                children=[
                    html.Div(
                        [
                            html.Label("Data source"),
                            dcc.RadioItems(
                                id="source-mode",
                                options=[
                                    {"label": "By date", "value": "date"},
                                    {"label": "By file", "value": "file"},
                                ],
                                value="date",
                                inline=True,
                                className="radio-row",
                            ),
                        ],
                        className="field mode-field",
                    ),
                    html.Div(
                        [
                            html.Label("Basemap"),
                            dcc.Dropdown(
                                id="basemap-selector",
                                options=[
                                    {"label": "Street map", "value": "street"},
                                    {"label": "Satellite", "value": "satellite"},
                                ],
                                value="street",
                                clearable=False,
                                searchable=False,
                            ),
                        ],
                        className="field basemap-field",
                    ),
                    html.Div(
                        [
                            html.Label("Dates (multi-select)"),
                            dcc.Dropdown(
                                id="date-selector",
                                options=[{"label": day, "value": day} for day in available_dates],
                                value=default_dates,
                                multi=True,
                                placeholder="Select one or more dates",
                            ),
                        ],
                        id="date-control",
                        className="field grow-field",
                    ),
                    html.Div(
                        [
                            html.Label("Workspace file"),
                            dcc.Dropdown(
                                id="file-selector",
                                options=[
                                    {
                                        "label": str(entry.path.relative_to(resolved_data_dir)),
                                        "value": str(entry.path),
                                    }
                                    for entry in catalog
                                ],
                                value=default_file,
                                placeholder="Select a GPS file",
                            ),
                            dcc.Upload(
                                id="file-upload",
                                children=html.Div(["Drop a file here or ", html.A("browse")]),
                                multiple=False,
                                className="upload-box",
                            ),
                        ],
                        id="file-control",
                        className="field grow-field hidden",
                    ),
                    html.Button("Load tracks", id="load-button", n_clicks=0, className="primary-button"),
                ],
            ),
            html.Div(id="load-error", role="alert", className="error-message"),
            html.Div(id="summary-cards", className="summary-row"),
            dcc.Tabs(
                id="main-tabs",
                value="overview",
                children=[
                    dcc.Tab(
                        label="Track overview",
                        value="overview",
                        children=[
                            dcc.Loading(
                                dcc.Graph(
                                    id="static-map",
                                    figure=empty_figure(),
                                    config=MAP_CONFIG,
                                    className="map-graph",
                                ),
                                type="circle",
                            ),
                            html.Div(
                                [html.H2("Data timeline"), html.Div(id="gap-summary", className="gap-summary")],
                                className="section-heading",
                            ),
                            dcc.Graph(
                                id="gap-timeline",
                                figure=empty_figure(),
                                config={"displayModeBar": False},
                                className="timeline-graph",
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Track playback",
                        value="playback",
                        children=[
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Label("Playback date"),
                                            dcc.Dropdown(id="playback-day", clearable=False),
                                        ],
                                        className="field playback-day-field",
                                    ),
                                    html.Div(id="current-time", className="current-time"),
                                ],
                                className="playback-heading",
                            ),
                            dcc.Graph(
                                id="playback-map",
                                figure=empty_figure("Load GPS data to start playback"),
                                config=MAP_CONFIG,
                                className="map-graph",
                            ),
                            html.Div(
                                [
                                    html.Button("▶ Play", id="play-button", n_clicks=0, className="primary-button"),
                                    html.Button("↺ Replay", id="reset-button", n_clicks=0, className="secondary-button"),
                                    html.Div(
                                        [
                                            html.Label("Speed"),
                                            dcc.Dropdown(
                                                id="speed-selector",
                                                options=[
                                                    {"label": "1×", "value": 1},
                                                    {"label": "5×", "value": 5},
                                                    {"label": "20×", "value": 20},
                                                    {"label": "50×", "value": 50},
                                                    {"label": "200×", "value": 200},
                                                ],
                                                value=20,
                                                clearable=False,
                                                searchable=False,
                                            ),
                                        ],
                                        className="speed-field",
                                    ),
                                    html.Div(id="playback-event", className="playback-event", **{"aria-live": "polite"}),
                                ],
                                className="playback-controls",
                            ),
                            dcc.Slider(
                                id="playback-slider",
                                min=0,
                                max=0,
                                value=0,
                                step=1,
                                updatemode="mouseup",
                                marks={0: ""},
                                tooltip={"placement": "bottom", "always_visible": False},
                            ),
                            html.Div(id="current-gap", className="current-gap", **{"aria-live": "polite"}),
                        ],
                    ),
                    dcc.Tab(
                        label="Speed heatmap",
                        value="speed-heatmap",
                        children=[
                            html.Div(
                                [
                                    html.H2("Calculated speed heatmap"),
                                    html.P(
                                        "Color shows point-to-point GPS speed. Intervals longer than 60 seconds "
                                        "and implausible jumps above 60 m/s are excluded.",
                                        className="heatmap-note",
                                    ),
                                ],
                                className="section-heading heatmap-heading",
                            ),
                            dcc.Loading(
                                dcc.Graph(
                                    id="speed-map",
                                    figure=empty_figure("Load GPS data to calculate speed"),
                                    config=MAP_CONFIG,
                                    className="map-graph",
                                ),
                                type="circle",
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    @app.callback(
        Output("date-control", "className"),
        Output("file-control", "className"),
        Input("source-mode", "value"),
    )
    def show_source_control(mode: str) -> tuple[str, str]:
        if mode == "file":
            return "field grow-field hidden", "field grow-field"
        return "field grow-field", "field grow-field hidden"

    @app.callback(
        Output("dataset-key", "data"),
        Output("gap-timeline", "figure"),
        Output("summary-cards", "children"),
        Output("gap-summary", "children"),
        Output("playback-day", "options"),
        Output("playback-day", "value"),
        Output("date-selector", "options"),
        Output("load-error", "children"),
        Input("load-button", "n_clicks"),
        State("source-mode", "value"),
        State("date-selector", "value"),
        State("file-selector", "value"),
        State("file-upload", "contents"),
        State("file-upload", "filename"),
    )
    def load_dataset(
        _clicks: int,
        mode: str,
        selected_dates: list[str] | None,
        selected_file: str | None,
        upload_contents: str | None,
        upload_filename: str | None,
    ):
        try:
            if mode == "file":
                if upload_contents and upload_filename:
                    frame = read_uploaded_file(upload_filename, upload_contents, timezone=timezone)
                elif selected_file:
                    frame = read_gps_files([Path(selected_file)], timezone=timezone)
                else:
                    raise ValueError("Select or upload a GPS file.")
            else:
                if not selected_dates:
                    raise ValueError("Select at least one date.")
                paths = [path for day in selected_dates for path in date_map.get(day, [])]
                frame = read_gps_files(paths, selected_dates=selected_dates, timezone=timezone)

            if frame.empty:
                raise ValueError("The selected data contain no valid time, latitude, and longitude records.")
            frame = calculate_track_speed(frame, GAP_THRESHOLD_SECONDS)
            key = cache.put(frame)
            gaps = detect_gaps(frame, GAP_THRESHOLD_SECONDS)
            days = sorted(frame["day"].unique())
            if gaps.empty:
                gap_text = "No data gaps longer than 60 seconds were found."
            else:
                longest = float(gaps["duration_seconds"].max())
                gap_text = f"{len(gaps)} gaps exceed 60 seconds; the longest is {format_duration(longest)}. Orange dashed lines connect gap endpoints and do not represent measured travel."
            return (
                key,
                build_gap_timeline(frame, GAP_THRESHOLD_SECONDS),
                _summary_cards(frame, len(gaps)),
                gap_text,
                _day_options(frame),
                days[0],
                _day_options(frame, available_dates),
                "",
            )
        except Exception as exc:  # UI boundary: show actionable parsing errors.
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                f"Load failed: {exc}",
            )

    @app.callback(
        Output("static-map", "figure"),
        Input("dataset-key", "data"),
        Input("basemap-selector", "value"),
    )
    def update_static_map(dataset_key: str | None, basemap: str):
        frame = cache.get(dataset_key)
        if frame is None:
            return empty_figure()
        return build_static_map(
            frame,
            GAP_THRESHOLD_SECONDS,
            basemap=basemap or "street",
        )

    @app.callback(
        Output("speed-map", "figure"),
        Input("dataset-key", "data"),
        Input("basemap-selector", "value"),
    )
    def update_speed_map(dataset_key: str | None, basemap: str):
        frame = cache.get(dataset_key)
        if frame is None:
            return empty_figure("Load GPS data to calculate speed")
        return build_speed_heatmap(
            frame,
            GAP_THRESHOLD_SECONDS,
            basemap=basemap or "street",
        )

    @app.callback(
        Output("playback-slider", "min"),
        Output("playback-slider", "max"),
        Output("playback-slider", "value"),
        Output("playback-slider", "marks"),
        Output("playback-timer", "disabled"),
        Output("play-button", "children"),
        Output("playback-event", "children"),
        Input("dataset-key", "data"),
        Input("playback-day", "value"),
        Input("playback-timer", "n_intervals"),
        Input("play-button", "n_clicks"),
        Input("reset-button", "n_clicks"),
        Input("speed-selector", "value"),
        Input("playback-slider", "drag_value"),
        State("playback-slider", "value"),
        State("playback-timer", "disabled"),
        State("playback-event", "children"),
    )
    def control_playback(
        dataset_key: str | None,
        day: str | None,
        _ticks: int,
        _play_clicks: int,
        _reset_clicks: int,
        speed: int,
        _drag_position: float | None,
        position: float | None,
        timer_disabled: bool,
        current_event: str | None,
    ):
        frame = cache.get(dataset_key)
        if frame is None or not day:
            return 0, 0, 0, {0: ""}, True, "▶ Play", ""
        day_frame = frame[frame["day"] == day].sort_values("ts")
        if day_frame.empty:
            return 0, 0, 0, {0: ""}, True, "▶ Play", ""
        start = day_frame["ts"].min()
        end = day_frame["ts"].max()
        duration = max(0, int((end - start).total_seconds()))
        trigger = ctx.triggered_id

        if trigger == "playback-slider":
            if not _manual_scrub_started(
                _drag_position,
                position,
                timer_disabled,
            ):
                return (no_update,) * 7
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                True,
                "▶ Play",
                "Playback paused while scrubbing.",
            )
        if trigger in {"dataset-key", "playback-day"} or position is None:
            return 0, duration, 0, _slider_marks(start, end), True, "▶ Play", ""
        if trigger == "play-button":
            new_disabled = not timer_disabled
            return 0, duration, min(position, duration), _slider_marks(start, end), new_disabled, ("▶ Play" if new_disabled else "❚❚ Pause"), (current_event or "")
        if trigger == "reset-button":
            return 0, duration, 0, _slider_marks(start, end), True, "▶ Play", "Returned to the start of the day."
        if trigger == "playback-timer" and not timer_disabled:
            next_position = min(
                float(position) + PLAYBACK_INTERVAL_MS / 1000 * int(speed or 1),
                duration,
            )
            event = current_event or ""
            global_gaps = detect_global_gaps(day_frame, GAP_THRESHOLD_SECONDS)
            for gap in global_gaps.itertuples(index=False):
                gap_start = (gap.start_time - start).total_seconds()
                gap_end = (gap.end_time - start).total_seconds()
                if float(position) <= gap_start < next_position or gap_start < float(position) < gap_end:
                    next_position = min(gap_end, duration)
                    event = (
                        f"Skipped a period with no GPS data: {gap.start_time:%H:%M:%S} — "
                        f"{gap.end_time:%H:%M:%S} ({format_duration(gap.duration_seconds)})"
                    )
                    break
            finished = next_position >= duration
            return 0, duration, next_position, _slider_marks(start, end), finished, ("▶ Play" if finished else "❚❚ Pause"), event
        return 0, duration, min(float(position), duration), _slider_marks(start, end), timer_disabled, ("▶ Play" if timer_disabled else "❚❚ Pause"), (current_event or "")

    @app.callback(
        Output("playback-map-view", "data"),
        Input("playback-map", "relayoutData"),
        State("playback-day", "value"),
        prevent_initial_call=True,
    )
    def remember_playback_map_view(relayout_data: dict | None, day: str | None):
        if not relayout_data or not day:
            return no_update
        mapbox_keys = {key: value for key, value in relayout_data.items() if key.startswith("mapbox.")}
        if not mapbox_keys:
            return no_update
        return {"day": day, "relayout": mapbox_keys}

    @app.callback(
        Output("playback-map", "figure"),
        Output("current-time", "children"),
        Output("current-gap", "children"),
        Input("dataset-key", "data"),
        Input("playback-day", "value"),
        Input("playback-slider", "value"),
        Input("basemap-selector", "value"),
        State("playback-map-view", "data"),
        State("playback-map", "figure"),
    )
    def update_playback_map(
        dataset_key: str | None,
        day: str | None,
        position: float | None,
        basemap: str,
        map_view: dict | None,
        current_figure: dict | None,
    ):
        frame = cache.get(dataset_key)
        if frame is None or not day:
            return empty_figure("Load GPS data to start playback"), "", ""
        day_frame = frame[frame["day"] == day].sort_values("ts")
        if day_frame.empty:
            return empty_figure("No GPS data are available for this date"), "", ""
        start = day_frame["ts"].min()
        current = start + pd.Timedelta(seconds=float(position or 0))
        gap_message = ""
        for gap in detect_global_gaps(day_frame, GAP_THRESHOLD_SECONDS).itertuples(index=False):
            if gap.start_time < current < gap.end_time:
                gap_message = (
                    f"Current time is inside a data gap: {gap.start_time:%H:%M:%S} — "
                    f"{gap.end_time:%H:%M:%S}. The last known position is retained while scrubbing."
                )
                break
        selected_basemap = basemap or "street"
        figure_meta = ((current_figure or {}).get("layout", {}).get("meta") or {})
        can_patch = (
            ctx.triggered_id == "playback-slider"
            and figure_meta.get("playback_day") == day
            and figure_meta.get("basemap") == selected_basemap
        )
        if can_patch:
            dynamic = playback_trace_updates(
                day_frame,
                current,
                GAP_THRESHOLD_SECONDS,
            )
            figure_patch = Patch()
            for index, trace in enumerate((current_figure or {}).get("data", [])):
                trace_meta = trace.get("meta") or {}
                source = str(trace_meta.get("source", ""))
                source_update = dynamic.get(source)
                if not source_update:
                    continue
                if trace_meta.get("role") == "speed-bin":
                    bin_index = int(trace_meta.get("bin", 0))
                    bin_values = source_update["speed_bins"][bin_index]
                    figure_patch["data"][index]["lat"] = bin_values["lat"]
                    figure_patch["data"][index]["lon"] = bin_values["lon"]
                elif trace_meta.get("role") == "current":
                    figure_patch["data"][index]["lat"] = source_update["current_lat"]
                    figure_patch["data"][index]["lon"] = source_update["current_lon"]
                    figure_patch["data"][index]["text"] = source_update["current_text"]
            return (
                figure_patch,
                current.strftime("%Y-%m-%d %H:%M:%S"),
                gap_message,
            )
        figure = build_playback_map(
            day_frame,
            current,
            GAP_THRESHOLD_SECONDS,
            basemap=selected_basemap,
        )
        if map_view and map_view.get("day") == day:
            apply_map_relayout(figure, map_view.get("relayout"))
        return (
            figure,
            current.strftime("%Y-%m-%d %H:%M:%S"),
            gap_message,
        )

    return app
