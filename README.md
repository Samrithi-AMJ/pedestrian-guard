# Dashcam Near-Miss Detector

I built this project myself as a dash-cam safety review tool. The application, analysis pipeline, and dashboard are my work; it uses third-party libraries, model weights, and tools noted below.

I use it to detect and track road users, estimate distance and closing speed from a single camera, predict vehicle paths, and review collision-risk scores. My web dashboard shows events alongside the video, risk timeline, and top-down radar, including pedestrian and visibility warnings.

![Web app: video, live radar, threat timeline and event table](docs/web-app.png)

## Features

- **Detection and tracking:** I use YOLOv8n with pretrained COCO weights to detect people, cars, trucks, buses, motorcycles, and bicycles. I use a Kalman filter with IoU and Hungarian matching to keep each track's identity.
- **Distance and speed from one camera:** I estimate these with a pinhole model and assumed vehicle heights, smoothed by a second Kalman filter on road-plane position.
- **Time to collision:** I blend world-based and looming-based estimates.
- **Risk score and events:** I calculate a score from 0 to 100, mapped to Safe, Caution, Warning, and Danger. Events are labelled cut-in, frontal, rear-end, or side left/right.
- **Pedestrian Guard:** I flag sustained pedestrian conflicts in the forward-camera path, with the event time, estimated distance, and time to reach. Warnings link to the video and show a playback banner and optional voice alert.
- **Automatic set-up:** I estimate the horizon from road lane lines and the frame step from the frame rate, so there are no camera settings to enter.
- **Visibility Check:** I estimate frame brightness and sharpness, and report the percentage of analyzed frames flagged as low-light or blurry along with their timestamps.
- **Web dashboard:** I can upload a video, review summary tiles and an estimated trip safety score, filter pedestrian and vehicle events, and click events or visibility times to seek the video. The dashboard also includes a per-vehicle threat timeline, radar, CSV download, and printable report.
- **Synthetic demo:** I included a rendered traffic scene with known answers, so I can test the analysis without external footage or a trained detector.

## Visibility Check

I measure visibility on each frame my pipeline analyzes (the selected video-frame stride), separately from object detection and collision-risk calculations:

- **Brightness:** mean grayscale pixel value. A frame is flagged low-light below `LOW_LIGHT_BRIGHTNESS_THRESHOLD` (`75.0`).
- **Blur:** variance of the grayscale image's Laplacian. A frame is flagged blurry below `BLUR_LAPLACIAN_VARIANCE_THRESHOLD` (`100.0`).
- **Overall label:** `Poor` if at least `POOR_VISIBILITY_PERCENT_THRESHOLD` (`10.0%`) of analyzed frames are flagged for either measure; otherwise `Good`. Results are `Unavailable` when no frames were analyzed.
- **Percentages and times:** percentages are calculated independently for low-light and blurry frames. The dashboard groups nearby flagged timestamps into clickable ranges that seek to the start of the range.

I keep these thresholds as code constants in `visibility.py`; they are not camera-calibrated or weather/road-visibility measurements. Low brightness can also lower the Laplacian variance, so a dark frame may count as blurry too. I treat the labels as review hints, not a definitive visibility or safety assessment.

## Screenshots

| Landing page | Risk over time (demo scene) |
|---|---|
| ![Landing page](docs/landing.png) | ![Risk timeline](docs/risk_timeline.png) |

## Quick start (Windows)

Requires Python 3.10 or newer.

```powershell
git clone https://github.com/KALITH2006/dashcam-near-miss-detector.git
cd dashcam-near-miss-detector
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe server.py        # web dashboard at http://localhost:5000
```

I open http://localhost:5000, drop in a dash-cam video, or press "Run the sample scene". On the results page, I can select a pedestrian warning, event, or visibility time to jump to that moment in the video.

The first real video I analyze downloads `yolov8n.pt` (about 6 MB). The third-party `ultralytics` package pulls in PyTorch, which is a large download. My app runs analysis on the CPU by default, so a long video can take a while.

### Command line

```powershell
.venv\Scripts\python.exe main.py --demo                       # synthetic scene, no video needed
.venv\Scripts\python.exe main.py --source clip.mp4 --front-camera --hfov 90 --horizon 0.5 --cam-height 1.3 --stride 2
```

Each run writes `annotated.mp4`, `events.csv`, `tracks.csv`, `summary.json` and `risk_timeline.png` to my output folder (`outputs/` by default).

## How it works

```
video -> automatic set-up -> frame visibility check
                         -> YOLOv8 -> tracker -> distance and speed -> TTC and path -> risk score -> events
```

| Stage | File | Method |
|---|---|---|
| Set-up | `calibrate.py` | Horizon from Hough lines (median vanishing point over 12 frames), frame step from fps |
| Detection | `detector.py` | Ultralytics YOLO, classes: bicycle, car, motorcycle, bus, truck |
| Tracking | `tracker.py`, `kalman.py` | Kalman on (cx, cy, w, h), IoU gate 0.2, Hungarian assignment, 4 hits to confirm |
| Distance | `risk.py` | `Z = f * H_real / h_px`, `X = (cx - W/2) * Z / f` |
| Motion | `risk.py` | Kalman on (X, Z) gives relative velocity. Noise grows with range |
| TTC | `risk.py` | `0.6 * (Z - L) / closing + 0.4 * h / (dh/dt)` |
| Prediction | `risk.py` | Constant velocity over 3 s |
| Risk | `risk.py` | `100 * (0.5 ttc + 0.2 dist + 0.3 path) * (0.5 + 0.5 path)`, smoothed |
| Events | `risk.py` | Risk at or above 50 for 6 updates in a row. Peak at or above 75 is "collision imminent" |
| Pedestrian Guard | `pedestrian.py` | Sustained forward-path pedestrian conflicts, reported separately from vehicle events |
| Visibility | `visibility.py` | Mean grayscale brightness and variance of Laplacian for each analyzed frame |
| Interface | `server.py`, `web/index.html` | Flask API and single-page dashboard; timeline and radar are drawn on canvas |

I keep risk thresholds and weights in `config.py`.

## Results so far

These are results from my runs on a synthetic scene and a compilation of dash-cam near-miss clips. I do not have labelled ground truth yet, so I have not measured accuracy (hit rate or false alarms).

- **Synthetic scene (known answers):** my analysis flags both real threats (peak risk 85 and 99), while the two safe vehicles stay near zero.
- **Visibility Check (20-second synthetic clip):** I measured all 400 normal frames as Good (0% low-light, 0% blurry). A darkened copy was Poor (100% low-light, 100% blurry); a blurred copy was Poor (0% low-light, 100% blurry). The overlap on dark frames shows a limitation of my simple estimate.
- **Real clips:** in my spot checks, one clip had two clear near-misses (a car pulling out about 6 m ahead and a car turning across at about 3 m). Close pass-bys can also be flagged, and I found a few events unclear.
- **Automatic horizon:** on one clip, my estimate matched a hand-measured value (0.57).

## Limitations

- My distances use assumed vehicle heights and a fixed field of view (90 degrees) and camera height (1.3 m), so they are rough, especially far away.
- I do not compensate for the ego vehicle's own motion. Swerving or braking shifts the whole image and distorts speed estimates.
- My tracker can lose and re-create vehicles, so one car can appear under several IDs.
- Vehicles cut off by the frame edge can produce wrong distances, and a close pass beside the car can score as dangerous.
- My visibility thresholds are simple image-wide heuristics. Darkness can also trigger the blur measure, and a Good result does not guarantee that road users are visible.
- My analysis is intended for vehicle-mounted forward or rear cameras, not fixed CCTV or helmet cameras.
- I have not tested this project on night footage or on a GPU.

## Project layout

```
main.py          command-line entry point
server.py        web app backend
web/index.html   web app front end
pipeline.py      video -> annotated video, CSV files, plot
calibrate.py     automatic camera set-up
detector.py      YOLO detector (and a simulated detector for the demo)
tracker.py       multi-object tracker
kalman.py        constant-velocity Kalman filter
risk.py          distance, TTC, path prediction, risk score, events
pedestrian.py     pedestrian conflict guard
visibility.py    frame brightness and blur estimate
viz.py           drawing on the annotated video
demo_video.py    synthetic traffic scene with ground truth
config.py        all settings
```

## Ideas for next steps

1. Label near-miss times in a set of clips and report hit rate, false alarms per minute and detection delay.
2. Compensate for camera motion before computing vehicle speeds.
3. Compare world-only, looming-only and blended TTC.
4. Evaluate on a labelled public dataset such as BDD100K, DADA-2000 or Nexar.
5. Try larger YOLO models for small, distant vehicles and night footage.

## Data

I included a synthetic demo video, but no real dash-cam footage. Some clips I used while developing and checking the project were re-uploads from video sites; I do not own or redistribute them. Please use your own footage or a dataset with a suitable licence.

## Licence

I released my code under the [MIT Licence](LICENSE). That licence covers the code in this repository only. The YOLOv8 weights and the third-party `ultralytics` package have their own licence (AGPL-3.0); check their terms before using them in a product.
