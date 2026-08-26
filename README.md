# Combine Harvest GPS Viewer

A lightweight, local GPS visualization application built with Python, Dash, and Plotly. It is designed for inspecting combine-harvester GPS records without requiring MATLAB or uploading data to an external service.

## Features

- Select one or more dates and display multiple days of GPS tracks together.
- Select or upload `.h5`, `.hdf5`, `.csv`, `.log`, and `.txt` GPS files.
- Switch between a street map and satellite imagery.
- Mark data gaps longer than 60 seconds on both the map and timeline.
- Play, pause, scrub, replay, and change the playback speed for a single day.
- Skip intervals with no GPS observations during playback while clearly reporting the skipped interval.
- Keep the user's map zoom and position while playback is running.
- Display each day's total time span in the date selectors.
- Show a speed heatmap calculated from consecutive GPS observations.

## Installation

Python 3.11 or 3.12 is recommended.

```powershell
git clone https://github.com/HowardQIN9/Combine_Harvest_GPS_viz.git
cd Combine_Harvest_GPS_viz
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the Viewer

On Windows, double-click `start_viewer.bat`, or run:

```powershell
python app.py
```

Then open <http://127.0.0.1:8050> in a browser.

By default, the application scans `../isoblue_6088_full/gps`. To use another directory:

```powershell
python app.py --data-dir D:\gps-data
```

Satellite imagery requires an internet connection. GPS files remain on the local computer.

## Time Zone

Unix timestamps are converted to `America/New_York` by default. Set a different time zone before starting the application if needed:

```powershell
$env:GPS_VIEWER_TIMEZONE = "America/Denver"
python app.py
```

## Required GPS Fields

The loader recognizes common field aliases. Each input file must contain:

- Time: `ts`, `timestamp`, `time`, `datetime`, `gpsTimeAsUnixTimeInS`, or a supported equivalent.
- Latitude: `lat`, `latitude`, `lats`, or a supported equivalent.
- Longitude: `lon`, `longitude`, `lons`, or a supported equivalent.

Speed, heading, and altitude fields are optional.

## Speed Heatmap

Heatmap speed is calculated independently for each date and source file:

1. Sort observations by timestamp.
2. Calculate the Haversine distance between consecutive coordinates.
3. Divide distance by elapsed time to obtain meters per second.
4. Exclude non-positive intervals, gaps longer than 60 seconds, and implausible speeds above 60 m/s.

The playback map and speed heatmap share a fixed 0–10 m/s color scale so colors are directly comparable across dates and pages. Low speeds are red, middle speeds are yellow, and speeds at or above 10 m/s are green. Heatmap hover labels show both m/s and km/h.

## Tests

```powershell
python -m pytest -q
```
