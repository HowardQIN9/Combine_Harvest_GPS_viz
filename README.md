# GPS Viewer

一个本地运行的 Python GPS Viewer，支持：

- 按日期选择并同时显示多天轨迹；
- 选择或上传 `.h5`、`.hdf5`、`.csv`、`.log`、`.txt` GPS 文件；
- 标出超过 60 秒的数据缺口；
- 单日轨迹播放、暂停、拖动、重播和倍速播放；
- 自动跳过完全无 GPS 数据的长时间区间，同时显示跳过说明。

## 安装

建议使用 Python 3.11 或 3.12：

```powershell
cd E:\WM4Tractor\gps-viewer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 启动

双击 `start_viewer.bat`，或者运行：

```powershell
python app.py
```

然后打开 <http://127.0.0.1:8050>。

默认扫描 `..\isoblue_6088_full\gps`。也可以指定其他数据目录：

```powershell
python app.py --data-dir D:\gps-data
```

Unix 时间戳默认转换为 `America/New_York`。如需改变：

```powershell
$env:GPS_VIEWER_TIMEZONE = "America/Denver"
python app.py
```

## 文件字段

读取层会自动识别常见字段别名。最少需要：

- 时间：`ts`、`timestamp`、`time`、`gpsTimeAsUnixTimeInS` 等；
- 纬度：`lat`、`latitude`、`lats`；
- 经度：`lon`、`longitude`、`lons`。

速度、航向和海拔是可选字段。

