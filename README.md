# SmartTraffic CV

A deep learning traffic-analytics dashboard. It watches highway camera video, detects and tracks vehicles with a YOLO11 neural network, counts them as they cross a virtual line, flags vehicles driving the wrong way, and stores everything locally so you can review totals and evidence in a Streamlit web app.

## Contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [The dataset](#the-dataset)
4. [Fine-tuning the model](#fine-tuning-the-model)
5. [Project structure](#project-structure)
6. [Installation and running](#installation-and-running)
7. [Using the dashboard](#using-the-dashboard)
8. [Data storage](#data-storage)
9. [Testing](#testing)
10. [Limitations](#limitations)

## What it does

| Feature | Description |
| --- | --- |
| Vehicle detection | Finds cars, motorcycles, buses and trucks in every frame with YOLO11. |
| Multi-object tracking | ByteTrack gives each vehicle a persistent ID across frames. |
| Tripwire counting | A horizontal line is drawn across the frame. Each tracked vehicle is counted once, when its center crosses the line. |
| Wrong-way alerts | A vehicle moving against the configured traffic direction is flagged, and a snapshot is saved as evidence. |
| Analytics | Totals per vehicle class, plus daily and hourly summaries, stored in SQLite. |
| Input sources | Local clip, uploaded `.mp4`/`.avi`, webcam, or an RTSP stream. |

## How it works

```
video frame ──► YOLO11 detector ──► ByteTrack ──► per-vehicle track (ID + center point)
                (deep learning)                        │
                                      ┌────────────────┴────────────────┐
                                      ▼                                 ▼
                              crossed the tripwire?           moving against the
                              → "count" event                 expected direction?
                                                              → "wrong_way" event + snapshot
                                      └────────────────┬────────────────┘
                                                       ▼
                                          SQLite (events, snapshots)
                                                       ▼
                                           Streamlit dashboard
```

1. **Detection** ([traffic/pipeline.py](traffic/pipeline.py)). Each frame goes through a YOLO11 convolutional neural network. It returns bounding boxes, a class and a confidence score. Only vehicle classes are kept, and boxes below the confidence threshold (default 0.35) are dropped. The vehicle class ids are looked up by name from the model, so the 80-class COCO model and the 4-class fine-tuned model both work.
2. **Tracking.** ByteTrack links detections between frames and assigns each vehicle a stable track ID. Without it, one vehicle would look like a new object every frame and be counted many times.
3. **Counting** ([traffic/analytics.py](traffic/analytics.py)). For every track the app compares the previous and current center point. If the segment between them crosses the tripwire, the vehicle is counted. Each track ID is counted at most once.
4. **Wrong-way detection.** The app keeps a short trail (last 8 positions) per track. It compares the direction the vehicle has moved with the configured expected direction using the cosine of the angle between them. If the vehicle has moved at least 12 px and the alignment is below -0.35, it is flagged once, and the annotated frame is saved as a snapshot.
5. **Storage** ([traffic/storage.py](traffic/storage.py)). Every count and violation is written to SQLite with a session ID, timestamp, source name, track ID, class and confidence.
6. **Dashboard** ([app.py](app.py)). Streamlit shows the live annotated video, totals, daily and hourly charts, and violation evidence.

## The dataset

`archive.zip` is the UCSD / Washington State DOT **Traffic Database** (A. Chan and N. Vasconcelos, CVPR 2005 and IEEE IV 2005).

- 254 short video clips (about 50 frames each, 320x240) of southbound traffic on I-5 in Seattle, from a fixed camera, recorded on 5 and 6 August 2004.
- Each clip is labelled by congestion level: **light** (free flowing), **medium** (reduced speed) or **heavy** (stopped or very slow).
- Metadata per clip includes time, weather (clear, overcast, rain) and notes such as drops on the lens. See `info.txt` inside the archive.
- The first frame of every clip is corrupted by another video signal, so processing starts from the second frame.
- Important: the dataset has **no bounding boxes**. It cannot be used to train a detector with ground-truth labels directly. It also contains `.mat` files with cropped patches used in the original papers, which this project does not use.

The clips are used in two ways: as sample footage for the dashboard, and as training images for fine-tuning.

## Fine-tuning the model

The base model is COCO-pretrained `yolo11n.pt`, which works on general photos but is not adapted to this low-resolution, fixed highway camera. Fine-tuning is transfer learning: start from the pretrained weights and keep training on footage from this camera.

Because the dataset has no boxes, [scripts/finetune.py](scripts/finetune.py) uses **pseudo-labelling** (knowledge distillation):

1. Extract every 2nd frame from each clip, skipping the corrupted first frame.
2. Run a larger, more accurate teacher model (`yolo11x.pt`, confidence 0.4) on each frame. Its boxes for car, motorcycle, bus and truck are saved as YOLO-format labels.
3. Split the clips 80/20 into train and validation **by clip**, with a fixed seed. Frames from one clip are nearly identical, so splitting by frame would leak the answers into validation.
4. Fine-tune `yolo11n.pt` on the pseudo-labels and save the best weights as `yolo11n-traffic.pt`.

```bash
python scripts/finetune.py --archive archive.zip --teacher yolo11x.pt --epochs 30
```

| Setting | Default |
| --- | --- |
| Base model | `yolo11n.pt` |
| Classes | car, motorcycle, bus, truck |
| Epochs / image size / batch | 30 / 320 px / 32 |
| Early stopping | patience 10 |
| Device | `mps` (Apple GPU). Use `--device 0` for an NVIDIA GPU, or `cpu`. |

For a better result on a stronger GPU, try `--imgsz 640 --epochs 50`, or a larger base such as `--base yolo11s.pt`. Labelling and training run in one command. If the script is interrupted while labelling, it starts labelling again from scratch.

After training, type `yolo11n-traffic.pt` into the sidebar's "Model YOLO" field.

**Status and how to read the results.** The fine-tune has not been run to completion yet, so no `yolo11n-traffic.pt` and no metrics are included. When it runs, the script prints mAP50 and mAP50-95 on the held-out clips. These scores are measured against the teacher's pseudo-labels, not human annotation. They show how well the small model imitates the teacher on this camera, not true accuracy. Real accuracy needs a hand-labelled test set.

## Project structure

```
app.py                  Streamlit dashboard
traffic/pipeline.py     YOLO11 detection + ByteTrack, counting and wrong-way events
traffic/analytics.py    Line-crossing and wrong-way geometry
traffic/storage.py      SQLite storage and aggregate queries
scripts/finetune.py     Pseudo-labelling and fine-tuning script
tests/                  Unit tests for analytics and storage
video/                  Local .avi clips shown in the sidebar
data/                   SQLite database and violation snapshots (git-ignored)
archive.zip             UCSD / WSDOT traffic dataset
yolo11n.pt              Pretrained base weights
.streamlit/config.toml  Disables the file watcher (avoids a PyTorch warning)
```

## Installation and running

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Ultralytics downloads `yolo11n.pt` on first use if it is missing. A CPU is enough to run the app. A CUDA or Apple GPU is recommended for real-time speed. Restart Streamlit after changing code.

## Using the dashboard

The sidebar controls the analysis:

- **Sumber video:** a local clip from `video/`, an uploaded `.mp4`/`.avi`, webcam 0, or an RTSP URL.
- **Model YOLO:** weights file, `yolo11n.pt` by default.
- **Confidence minimum:** detection threshold (0.1 to 0.9).
- **Posisi garis hitung:** vertical position of the tripwire as a percentage of frame height.
- **Arah lalu lintas resmi:** the legal direction of traffic (right, left, up or down in the image). Set it to match your camera view.
- **Maksimum frame:** stop after N frames (0 means until the video ends).

Press **Mulai analisis** to start. The tabs are:

- **Ringkasan:** totals, a volume chart by vehicle class, daily and hourly summaries, and a button to reset all stored data after confirmation.
- **Analisis video:** the live annotated feed, per-class counts and inference time per frame.
- **Pelanggaran:** wrong-way events with the saved snapshot, class, time, source and confidence.

## Data storage

Events go to `data/smarttraffic.sqlite3`, table `traffic_events`:

| Column | Meaning |
| --- | --- |
| `session_id` | One id per analysis run |
| `occurred_at` | Timestamp |
| `source` | Clip name, webcam or RTSP label |
| `track_id` | ByteTrack vehicle id |
| `vehicle_class` | car, motorcycle, bus or truck |
| `confidence` | Detection confidence |
| `event_type` | `count` or `wrong_way` |
| `snapshot_path` | Evidence image for violations |

Wrong-way snapshots are saved in `data/snapshots/`. Both are local and excluded from version control.

## Testing

```bash
python -m unittest discover -s tests
```

The tests cover the line-crossing and wrong-way geometry and the SQLite storage and aggregation.

## Limitations

- The 85% mAP and 35 ms/frame targets need validation on labelled footage and the target hardware. This project does not guarantee either.
- Wrong-way detection is a heuristic based on image-space movement, not calibrated lane geometry. It depends on a correctly chosen expected direction and a camera that looks along the road.
- Tracking and counting quality depend on the detector. In heavy, stop-and-go traffic, occlusion can cause ID switches and miscounts.
- The dataset is 2004, low resolution and from one camera, so results may not transfer to other cameras.
- Not implemented: license plate recognition, cloud sync, or a production multi-camera service.
