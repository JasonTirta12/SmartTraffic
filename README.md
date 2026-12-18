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
| Congestion detection | Classifies traffic as **lancar** (free flowing), **padat** (busy) or **macet** (jammed) from vehicle count, average speed and road occupancy. |
| Red-light violations | A stop line plus a traffic-light state (manual or detected from the camera image). A vehicle crossing the stop line in the legal direction while the light is red is recorded, with a snapshot. |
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
5. **Congestion** ([traffic/analytics.py](traffic/analytics.py)). Each frame gives the number of vehicles, the median speed of the tracks (distance per frame as a fraction of the frame diagonal, so it does not depend on resolution) and the fraction of the frame covered by vehicle boxes. These are smoothed over the last 15 frames. Many vehicles moving slowly means *macet*, a moderate version means *padat*, otherwise *lancar*. An event is saved when the state changes to padat or macet.
6. **Red-light enforcement** ([traffic/signal.py](traffic/signal.py)). The light state is either set by hand or read from a rectangle you place over the traffic light: the app finds the bright, saturated pixels in that area and picks red, yellow or green by hue. When the state is red, any track that crosses the stop line moving along the legal direction is recorded once.
7. **Storage** ([traffic/storage.py](traffic/storage.py)). Every count and violation is written to SQLite with a session ID, timestamp, source name, track ID, class and confidence.
8. **Dashboard** ([app.py](app.py)). Streamlit shows the live annotated video, totals, daily and hourly charts, and violation evidence.

## The dataset

`archive.zip` is the UCSD / Washington State DOT **Traffic Database** (A. Chan and N. Vasconcelos, CVPR 2005 and IEEE IV 2005).

- 254 short video clips (about 50 frames each, 320x240) of southbound traffic on I-5 in Seattle, from a fixed camera, recorded on 5 and 6 August 2004.
- Each clip is labelled by congestion level: **light** (free flowing), **medium** (reduced speed) or **heavy** (stopped or very slow).
- Metadata per clip includes time, weather (clear, overcast, rain) and notes such as drops on the lens. See `info.txt` inside the archive.
- The first frame of every clip is corrupted by another video signal, so processing starts from the second frame.
- Important: the dataset has **no bounding boxes**. It cannot be used to train a detector with ground-truth labels directly. It also contains `.mat` files with cropped patches used in the original papers, which this project does not use.

The clips are used in two ways: as sample footage for the dashboard, and as training images for fine-tuning.

## Fine-tuning the model

The base model is COCO-pretrained `yolo11n.pt`, which works on general photos but is not adapted to these fixed highway cameras. Fine-tuning is transfer learning: start from the pretrained weights and keep training on footage from these cameras. The goal is a small, fast model whose accuracy is close to the large `yolo11x.pt`.

The clips live in two folders, both searched recursively:

```
video/avi/   254 UCSD I-5 clips, 320x240, ~50 frames each
video/mp4/   100 longer clips, 960x540, 25 fps (MVI_xxxyy.mp4)
```

Because the clips have no boxes, [scripts/finetune.py](scripts/finetune.py) uses **pseudo-labelling** (knowledge distillation):

1. A large teacher (`yolo11x.pt` at 960 px, confidence 0.25) **tracks** vehicles through every clip with ByteTrack. `.avi` clips are tracked on every frame (skipping the corrupted first frame), `.mp4` clips on every 2nd frame (`--mp4-track-stride`).
2. The labels are cleaned with the tracks: tracks seen in fewer than 3 frames are dropped as flicker, gaps of up to 2 frames are filled by interpolation, and each track keeps one majority-vote class.
3. Every 2nd `.avi` frame (`--stride`) and every 10th `.mp4` frame (`--hd-stride`) is saved as a training image with its labels.
4. Validation takes whole **groups**, about 20% per format: `.avi` clips by hour block (from the file name), `.mp4` clips by recording site (the first 3 digits of `MVI_xxxyy`). Neighbouring clips are nearly identical, so splitting by frame or by clip would leak the answers into validation.
5. `yolo11n.pt` is fine-tuned on the pseudo-labels (640 px, AdamW, backbone frozen, no vertical flip) and the best weights are saved as `yolo11n-traffic.pt`.
6. The stock model, the fine-tuned model and the teacher are scored on the same validation frames, with mAP and inference time per image.

```bash
python scripts/finetune.py --video-dir video --device 0 --export-manual 100
```

| Setting | Default |
| --- | --- |
| Base model / teacher | `yolo11n.pt` / `yolo11x.pt` at 960 px |
| Classes | car, motorcycle, bus, truck |
| Epochs / image size / batch | 80 / 640 px / 32 |
| Optimizer | AdamW, lr0 0.001, first 10 layers frozen |
| Early stopping | patience 20 |
| Device | the first CUDA GPU if available, otherwise `cpu` (`--device mps` on a Mac) |

Labelling and training run in one command. The labels are cached in `--work` (default `runs/finetune_data`); pass `--relabel` to redo them. `--export-manual N` copies N validation frames with their pseudo-labels to `<work>/manual_label` as a starting point for hand labelling. If there are no clips in `video/`, `--archive archive.zip` extracts the `.avi` clips from the dataset archive instead.

After training, type `yolo11n-traffic.pt` into the sidebar's "Model YOLO" field.

**How to read the results.** The script's table is scored against the teacher's pseudo-labels, so it shows how closely the small model imitates the teacher; the teacher's own row is a ceiling, not a real score. True accuracy needs hand labels: [scripts/evaluate.py](scripts/evaluate.py) scores any set of models on a hand-labelled folder (`images/`, `labels/`), for example:

```bash
python scripts/evaluate.py --data runs/manual_test --models yolo11n.pt yolo11n-traffic.pt yolo11x.pt@960
```

## Project structure

```
app.py                  Streamlit dashboard
traffic/pipeline.py     YOLO11 detection + ByteTrack, counting and wrong-way events
traffic/analytics.py    Line-crossing and wrong-way geometry
traffic/signal.py       Traffic-light colour detection
traffic/storage.py      SQLite storage and aggregate queries
scripts/finetune.py     Pseudo-labelling and fine-tuning script
scripts/evaluate.py     Scores detectors on a hand-labelled test set
scripts/eval_congestion.py  Checks the congestion classifier against the dataset labels
tests/                  Unit tests for analytics and storage
video/                  Local clips shown in the sidebar: video/avi and video/mp4 (git-ignored)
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
- **Lampu merah persimpangan:** choose the light state (off, automatic colour detection, or manual red/yellow/green), the stop-line position, and for automatic mode the rectangle where the traffic light appears.
- **Maksimum frame:** stop after N frames (0 means until the video ends).

Press **Mulai analisis** to start. The tabs are:

- **Ringkasan:** totals, a volume chart by vehicle class, daily and hourly summaries, and a button to reset all stored data after confirmation.
- **Analisis video:** the live annotated feed, per-class counts, the current traffic condition and light state, and inference time per frame.
- **Kemacetan:** the history of times when traffic became padat or macet.
- **Pelanggaran:** wrong-way and red-light events with the saved snapshot, class, time, source and confidence.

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
| `event_type` | `count`, `wrong_way`, `red_light` or `congestion` (for congestion events, `vehicle_class` holds the level, padat or macet) |
| `snapshot_path` | Evidence image for violations |

Wrong-way snapshots are saved in `data/snapshots/`. Both are local and excluded from version control.

## Testing

```bash
python -m unittest discover -s tests
```

The tests cover the line-crossing, wrong-way, congestion and red-light logic, the light colour detector, and the SQLite storage and aggregation.

### Congestion accuracy

The dataset labels every clip light, medium or heavy, which maps to lancar, padat and macet. `scripts/eval_congestion.py` runs the whole pipeline on a sample of labelled clips and prints a confusion matrix:

```bash
PYTHONPATH=. python scripts/eval_congestion.py --per-class 25
```

With the first guess at the thresholds, accuracy was 63% on 60 clips; the main error was calling "medium" clips jammed. The thresholds were then tuned on one half of 120 clips and checked on the other half: **65% before, 80% after** on the half not used for tuning (a 3-class guess scores 33%). This is clip-level agreement with human labels on one camera, with the stock `yolo11n.pt` model, so treat it as a rough indication rather than a guarantee for other cameras.

## Limitations

- The 85% mAP and 35 ms/frame targets need validation on labelled footage and the target hardware. This project does not guarantee either.
- Red-light detection is only as good as the light state. Automatic colour detection needs the traffic light to be visible and large enough in the image, and a lit lamp of a similar colour elsewhere in the rectangle can fool it. The stop line is a straight horizontal line, so it does not follow a curved or angled stop line. Use the manual state when in doubt.
- Congestion is judged for the whole view, not per lane, and the dataset only supports a clip-level check.
- Wrong-way detection is a heuristic based on image-space movement, not calibrated lane geometry. It depends on a correctly chosen expected direction and a camera that looks along the road.
- Tracking and counting quality depend on the detector. In heavy, stop-and-go traffic, occlusion can cause ID switches and miscounts.
- The dataset is 2004, low resolution and from one camera, so results may not transfer to other cameras.
- Not implemented: license plate recognition, cloud sync, or a production multi-camera service.


coba dari data yang ada di fine tune model yolonya terus implmentasikan hal yang ingin saya lakukan.
