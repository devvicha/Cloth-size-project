# Cloth Size Project (T‑Shirt Measurement)

This project uses:

- **OpenCV** for camera input, ArUco marker detection, contour extraction, and drawing overlays
- **Ultralytics YOLO (pose)** to detect **12 keypoints** on a T‑shirt
- An **ArUco marker** in the scene to convert pixels → centimeters

The intended output is a live video window with:

- Perimeter and measurements in **cm**
- The detected contour/perimeter outline
- Measurement lines/path segments (shoulder, chest, hem, sleeve, height)

## Setup

### Option A: Conda (recommended)

```bash
cd /Users/idea8/Desktop/Demo/Cloth-size-project
conda env create -f environment.yml
conda activate cloth-size
```

If `conda env create` is slow on your machine, this is an equivalent fast setup:

```bash
conda create -n cloth-size python=3.10 pip -y --solver libmamba -c conda-forge --override-channels --repodata-fn current_repodata.json
conda activate cloth-size
python -m pip install -r requirements.txt
```

### Option B: venv + pip

```bash
cd /Users/idea8/Desktop/Demo/Cloth-size-project
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Model weights

`maincode.py` needs a **YOLO pose weights file** (`.pt`).

Either:

- Put your weights at `keyp_model/best7.pt` (or `keyp_model/best.pt`), **or**
- Pass the path via `--model`

Example:

```bash
python3 maincode.py --model /full/path/to/best.pt
```

## Camera source (including iPhone)

### Option A (recommended on macOS): iPhone as webcam (Continuity Camera)

Once macOS sees your iPhone as a webcam, use a normal camera index:

```bash
python3 maincode.py --source 0
```

If you have more than one camera, try `--source 1`, `--source 2`, etc.

### Option B: iPhone as IP camera (HTTP/RTSP stream)

If you use an app that provides a stream URL, run:

```bash
python3 maincode.py --source "http://<iphone-ip>:<port>/<path>"
```

## ArUco marker sizing

The script uses `DICT_5X5_50` and the constant `--marker-perimeter-cm` (default `26.08`).

That value must match the **physical perimeter** of your printed marker:

- perimeter = `4 * side_length_cm`

If your marker is 5.0 cm per side, set:

```bash
python3 maincode.py --marker-perimeter-cm 20.0
```

## Rotation

If your camera comes in sideways, adjust rotation:

```bash
python3 maincode.py --rotate 0
python3 maincode.py --rotate 90
python3 maincode.py --rotate -90
python3 maincode.py --rotate 180
```

## Quit

Press **Q** in the OpenCV window to quit.

## Helpful options

- Save an annotated image (from webcam frame 1):

```bash
python3 maincode.py --source 0 --rotate 0 --max-frames 1 --no-gui --output ./out.jpg
```

- Process a single image and save the result:

```bash
python3 maincode.py --image /path/to/photo.jpg --output ./out.jpg
```
