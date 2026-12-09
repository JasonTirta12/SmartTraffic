# SmartTraffic CV

MVP dashboard for vehicle detection, ByteTrack tracking, tripwire counts, and wrong-way alerts. It uses YOLO11's COCO-pretrained `yolo11n.pt` weights and stores event metadata and evidence snapshots locally.

## Run

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The project disables Streamlit's file watcher to avoid a PyTorch `torch.classes` introspection warning. Restart Streamlit after changing code.

Ultralytics downloads `yolo11n.pt` on first use if it is not present locally. A compatible CPU can run the app; CUDA-capable hardware is recommended for real-time performance. The four vehicle categories use the matching COCO classes: car, motorcycle, bus, and truck.

Use the sidebar to select a local `.avi` clip from `video/`, upload an `.mp4`/`.avi`, choose a webcam, or enter an RTSP URL. The tripwire is horizontal; its location is configurable. Configure the expected traffic direction to match the camera view. Wrong-way detection compares a tracked object's recent image-space movement with that direction and is a configurable heuristic, not a substitute for calibrated lane geometry.

## Data and validation

SQLite event records are stored in `data/smarttraffic.sqlite3`; wrong-way evidence is stored in `data/snapshots/`. Both are local and excluded from version control. Each analysis run creates a new session. Counts are generated once per tracked ID when its center crosses the tripwire. The dashboard groups persisted counts into daily and hourly totals.

Run the analytics tests with:

```bash
python -m unittest discover -s tests
```

The product targets of 85% mAP and 35 ms/frame require validation with representative, labeled camera footage and target hardware. The pretrained COCO model and this MVP do not guarantee either target. This version does not implement ALPR, cloud sync, hourly historical aggregation, or a production multi-camera service.
