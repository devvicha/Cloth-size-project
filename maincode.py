import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from object_detector import HomogeneousBgDetector

# =========================
# Globals (initialized in main)
# =========================
MODEL_PATH_DEFAULTS = [
    Path("keyp_model") / "best7.pt",
    Path("keyp_model") / "best.pt",
    Path("best7.pt"),
    Path("best.pt"),
    Path("last.pt"),
]

model = None
object_detector = None
aruco_dict = None
aruco_parameters = None
aruco_detector = None
MARKER_PERIMETER_CM = 7  # physical perimeter (cm) of your printed marker

# ---------- KP schema ----------
NECK_TL, NECK_L, SHOULDER_L, SLEEVE_TIP_L, ARMPIT_L, HEM_L, HEM_R, ARMPIT_R, SLEEVE_TIP_R, SHOULDER_R, NECK_R, NECK_TR = range(12)

# =========================
# Smoothing config
# =========================
smoothed_measurements = {}
measurement_history = {}
SMOOTHING_FACTOR = 0.05
HISTORY_SIZE = 10

# --- Last-good-frame cache (persists overlay when detection drops) ---
_last_overlay = None          # last successfully annotated frame
_frames_since_detect = 0      # how many frames since last full detection
_MAX_STALE_FRAMES = 15        # reuse cache for up to N frames before showing raw

# =========================
# Utility functions
# =========================
def dist_cm(p1, p2, pixel_cm_ratio):
    return np.linalg.norm(np.array(p1) - np.array(p2)) / pixel_cm_ratio

def snap_to_contour(point, contour):
    contour_pts = contour[:, 0]
    closest = min(contour_pts, key=lambda p: np.linalg.norm(p - point))
    return closest

def contour_distance(contour, p1, p2):
    contour_pts = contour[:, 0]
    n = len(contour_pts)
    i1 = np.argmin(np.linalg.norm(contour_pts - p1, axis=1))
    i2 = np.argmin(np.linalg.norm(contour_pts - p2, axis=1))
    if i1 == i2:
        return 0.0
    if i1 > i2:
        i1, i2 = i2, i1

    d1 = sum(np.linalg.norm(contour_pts[i] - contour_pts[i+1]) for i in range(i1, i2))
    d2 = 0.0
    for i in range(i2, n-1):
        d2 += np.linalg.norm(contour_pts[i] - contour_pts[i+1])
    for i in range(0, i1):
        d2 += np.linalg.norm(contour_pts[i] - contour_pts[i+1])
    d2 += np.linalg.norm(contour_pts[-1] - contour_pts[0])
    return min(d1, d2)

# =========================
# ArUco Setup
# =========================
def init_aruco():
    global aruco_dict, aruco_parameters, aruco_detector

    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV ArUco module not found. Install opencv-contrib-python (not opencv-python)."
        )

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    if hasattr(cv2.aruco, "DetectorParameters"):
        aruco_parameters = cv2.aruco.DetectorParameters()
    else:
        aruco_parameters = cv2.aruco.DetectorParameters_create()

    # --- Tune for better detection on varied backgrounds ---
    aruco_parameters.adaptiveThreshWinSizeMin = 3
    aruco_parameters.adaptiveThreshWinSizeMax = 15
    aruco_parameters.adaptiveThreshWinSizeStep = 6
    aruco_parameters.adaptiveThreshConstant = 7
    aruco_parameters.minMarkerPerimeterRate = 0.02   # detect smaller markers
    aruco_parameters.maxMarkerPerimeterRate = 4.0
    aruco_parameters.polygonalApproxAccuracyRate = 0.05
    aruco_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    if hasattr(cv2.aruco, "ArucoDetector"):
        aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_parameters)
    else:
        aruco_detector = None


def detect_markers(img):
    # Convert to grayscale for faster + more reliable detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if aruco_detector is not None:
        corners, ids, rejected = aruco_detector.detectMarkers(gray)
    else:
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, aruco_dict, parameters=aruco_parameters
        )

    # If default failed, retry with contrast-enhanced image
    if ids is None or len(corners) == 0:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        if aruco_detector is not None:
            corners, ids, rejected = aruco_detector.detectMarkers(enhanced)
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(
                enhanced, aruco_dict, parameters=aruco_parameters
            )

    return corners, ids, rejected

# =========================
# Object detector
# =========================
# object_detector is initialized in main()

# =========================
# MAIN PROCESS FUNCTION
# =========================
# def process_image(img):
#     global smoothed_measurements, measurement_history

#     # Detect ArUco
#     corners, ids, _ = aruco_detector.detectMarkers(img)
#     if len(corners) == 0:
#         return img

#     cv2.polylines(img, [c.astype(np.int32) for c in corners], True, (0,255,0), 3)

#     aruco_perimeter = cv2.arcLength(corners[0][0], True)
#     MARKER_PERIMETER_CM = 26.08
#     pixel_cm_ratio = aruco_perimeter / MARKER_PERIMETER_CM

#     # Detect main contour
#     contours = object_detector.detect_objects(img)
#     if not contours:
#         return img

#     main_contour = max(contours, key=cv2.contourArea)
#     cv2.drawContours(img, [main_contour], -1, (0,0,255), 2)

#     # =========================
#     # RUN YOLO POSE
#     # =========================
#     results = model.predict(img, task="pose", verbose=False)

#     if not len(results) or not len(results[0].keypoints):
#         return img

#     r = results[0]
#     idx = int(np.argmax(r.boxes.conf.cpu().numpy())) if len(r.boxes) else 0
#     P = r.keypoints[idx].xy[0].cpu().numpy()
#     P = [(int(x), int(y)) for (x, y) in P]

#     # Map YOLO indices to measurement points
#     model_points = {
#         "neck_left": P[NECK_L],  # Left neckline
#         "neck_right": P[NECK_R],  # Right neckline
#         "neck_center": (
#             int((P[NECK_L][0] + P[NECK_R][0]) / 2),
#             int((P[NECK_L][1] + P[NECK_R][1]) / 2)
#         ),
#         "left_shoulder": P[SHOULDER_L],
#         "right_shoulder": P[SHOULDER_R],
#         "left_pit": P[ARMPIT_L],
#         "right_pit": P[SLEEVE_TIP_R],  # adjust if needed
#         "left_waist": P[WAIST_R],
#         "right_waist": P[WAIST_R],
#         "hem_left": P[HEM_L],
#         "hem_right": P[HEM_R],
#         "hem_center": (
#             int((P[HEM_L][0] + P[HEM_R][0]) / 2),
#             int((P[HEM_L][1] + P[HEM_R][1]) / 2)
#         ),
#         "sleeve_left_end": P[SLEEVE_TIP_L]
#     }

#     # Draw original model points
#     for name, pt in model_points.items():
#         cv2.circle(img, pt, 5, (255,255,255), -1)
#         cv2.putText(img, name, (pt[0]+5, pt[1]),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

#     # Snap to contour
#     snapped = {k: snap_to_contour(np.array(v), main_contour) for k,v in model_points.items()}

#     for p in snapped.values():
#         cv2.circle(img, tuple(map(int,p)), 4, (255,0,255), -1)

#     # =========================
#     # Measurements
#     # =========================
#     raw_measurements = {
#         "Shoulder Width": dist_cm(snapped["neck_left"],snapped["neck_right"], pixel_cm_ratio),
#         "Chest Width": dist_cm(snapped["left_pit"], snapped["right_pit"], pixel_cm_ratio),
#         "Hem Width": dist_cm(snapped["hem_left"], snapped["hem_right"], pixel_cm_ratio),
#         "Sleeve Length": contour_distance(main_contour, snapped["left_shoulder"],
#                                           snapped["sleeve_left_end"]) / pixel_cm_ratio
#     }

#     # Median + EMA smoothing
#     final_measurements = {}
#     for name, val in raw_measurements.items():
#         if val < 0 or val > 200:
#             continue

#         if name not in measurement_history:
#             measurement_history[name] = []

#         measurement_history[name].append(val)
#         if len(measurement_history[name]) > HISTORY_SIZE:
#             measurement_history[name].pop(0)

#         median_val = np.median(measurement_history[name])

#         if name not in smoothed_measurements:
#             smoothed_measurements[name] = median_val
#         else:
#             smoothed_measurements[name] = (
#                 SMOOTHING_FACTOR * median_val +
#                 (1 - SMOOTHING_FACTOR) * smoothed_measurements[name]
#             )

#         final_measurements[name] = smoothed_measurements[name]

#     # Display
#     y_text = 40
#     for name, val in final_measurements.items():
#         cv2.putText(img, f"{name}: {val:.1f} cm",
#                     (20, y_text),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, (0,255,255), 2)
#         y_text += 25

#     return img

# def process_image(img):
#     global smoothed_measurements, measurement_history



#     # Detect ArUco
#     corners, ids, _ = aruco_detector.detectMarkers(img)
#     if len(corners) == 0:
#         return img

#     cv2.polylines(img, [c.astype(np.int32) for c in corners], True, (0,255,0), 3)

#     aruco_perimeter = cv2.arcLength(corners[0][0], True)
#     MARKER_PERIMETER_CM = 23.08
#     pixel_cm_ratio = aruco_perimeter / MARKER_PERIMETER_CM

#     # Detect main contour
#     contours = object_detector.detect_objects(img)
#     if not contours:
#         return img

#     main_contour = max(contours, key=cv2.contourArea)
#     cv2.drawContours(img, [main_contour], -1, (0,0,255), 2)

#     # =========================
#     # RUN YOLO POSE
#     # =========================
#     results = model.predict(img, task="pose", verbose=False)

#     if not len(results) or not len(results[0].keypoints):
#         return img

#     r = results[0]
#     idx = int(np.argmax(r.boxes.conf.cpu().numpy())) if len(r.boxes) else 0
#     P = r.keypoints[idx].xy[0].cpu().numpy()
#     P = [(int(x), int(y)) for (x, y) in P]

#     # Map YOLO indices to measurement points
#     model_points = {
#         "neck_top_left": P[NECK_TL],  # Left top neck
#         "neck_top_right": P[NECK_TR],  # Right top neck
#         "neck_left": P[NECK_L],  # Left neckline
#         "neck_right": P[NECK_R],  # Right neckline
#         "neck_center": (
#             int((P[NECK_L][0] + P[NECK_R][0]) / 2),
#             int((P[NECK_L][1] + P[NECK_R][1]) / 2)
#         ),
#         "left_shoulder": P[SHOULDER_L],
#         "right_shoulder": P[SHOULDER_R],
#         "left_pit": P[ARMPIT_L],
#         "right_pit": P[ARMPIT_R],
#         # "left_waist": P[WAIST_L],
#         # "right_waist": P[WAIST_R],
#         "hem_left": P[HEM_L],
#         "hem_right": P[HEM_R],
#         "hem_center": (
#             int((P[HEM_L][0] + P[HEM_R][0]) / 2),
#             int((P[HEM_L][1] + P[HEM_R][1]) / 2)
#         ),
#         "sleeve_left_end": P[SLEEVE_TIP_L],
#         "sleeve_right_end": P[SLEEVE_TIP_R]
#     }

#     # Draw original model points
#     for name, pt in model_points.items():
#         cv2.circle(img, pt, 5, (255,255,255), -1)
#         cv2.putText(img, name, (pt[0]+5, pt[1]),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

#     # Snap to contour
#     snapped = {k: snap_to_contour(np.array(v), main_contour) for k,v in model_points.items()}

#     for p in snapped.values():
#         cv2.circle(img, tuple(map(int,p)), 4, (255,0,255), -1)

#     # =========================
#     # Measurements
#     # =========================
#     raw_measurements = {
#         "Shoulder Width": dist_cm(snapped["neck_left"],snapped["neck_right"], pixel_cm_ratio),
#         "Chest Width": dist_cm(snapped["left_pit"], snapped["right_pit"], pixel_cm_ratio),
#         "Hem Width": dist_cm(snapped["hem_left"], snapped["hem_right"], pixel_cm_ratio),
#         "Sleeve Length": contour_distance(main_contour, snapped["left_shoulder"],
#                                           snapped["sleeve_left_end"]) / pixel_cm_ratio
#     }

#     # Median + EMA smoothing
#     final_measurements = {}
#     for name, val in raw_measurements.items():
#         if val < 0 or val > 200:
#             continue

#         if name not in measurement_history:
#             measurement_history[name] = []

#         measurement_history[name].append(val)
#         if len(measurement_history[name]) > HISTORY_SIZE:
#             measurement_history[name].pop(0)

#         median_val = np.median(measurement_history[name])

#         if name not in smoothed_measurements:
#             smoothed_measurements[name] = median_val
#         else:
#             smoothed_measurements[name] = (
#                 SMOOTHING_FACTOR * median_val +
#                 (1 - SMOOTHING_FACTOR) * smoothed_measurements[name]
#             )

#         final_measurements[name] = smoothed_measurements[name]

#     # =========================
#     # DRAW MEASUREMENTS LINES
#     # =========================
#     # Shoulder Width (blue)
#     cv2.line(img, snapped["neck_left"], snapped["neck_right"], (255, 0, 0), 2)
#     # Chest Width (green)
#     cv2.line(img, snapped["left_pit"], snapped["right_pit"], (0, 255, 0), 2)
#     # Hem Width (red)
#     cv2.line(img, snapped["hem_left"], snapped["hem_right"], (0, 0, 255), 2)
#     # Sleeve Length (purple)
#     cv2.line(img, snapped["left_shoulder"], snapped["sleeve_left_end"], (255, 0, 255), 2)

#     # =========================
#     # Perimeter (yellow)
#     # Draw the perimeter of the T-shirt
#     perimeter_points = [tuple(p[0]) for p in main_contour]
#     cv2.polylines(img, [np.array(perimeter_points)], True, (255, 255, 0), 2)

#     y_text = 20  # Initialize y_text
#     total_perimeter = cv2.arcLength(main_contour, True) / pixel_cm_ratio
#     cv2.putText(img, f"Perimeter: {total_perimeter:.1f} cm",
#                 (20, y_text),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 0.6, (255,255,255), 2)
#     y_text += 25

#     # =========================
#     # Display measurements on screen
#     # y_text = 40
#     for name, val in final_measurements.items():
#         cv2.putText(img, f"{name}: {val:.1f} cm",
#                     (20, y_text),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.6, (0,255,255), 2)
#         y_text += 25

#     return img

def process_image(img):
    global smoothed_measurements, measurement_history
    global _last_overlay, _frames_since_detect

    h, w = img.shape[:2]
    frame_area = h * w

    # ------------------------------------------------------------------
    # 1. Detect ArUco
    # ------------------------------------------------------------------
    corners, ids, _ = detect_markers(img)
    if ids is None or len(corners) == 0:
        _frames_since_detect += 1
        if _last_overlay is not None and _frames_since_detect <= _MAX_STALE_FRAMES:
            # Reuse last good overlay (resized if needed)
            lh, lw = _last_overlay.shape[:2]
            if (lh, lw) == (h, w):
                return _last_overlay.copy()
        cv2.putText(img, "No ArUco marker detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img

    cv2.polylines(img, [c.astype(np.int32) for c in corners], True, (0, 255, 0), 3)

    aruco_perimeter = cv2.arcLength(corners[0][0], True)
    pixel_cm_ratio = aruco_perimeter / MARKER_PERIMETER_CM

    # ------------------------------------------------------------------
    # 2. Detect main contour (must be > 5% of frame area)
    # ------------------------------------------------------------------
    contours = object_detector.detect_objects(img)
    # Filter: keep only contours that are a significant part of the frame
    MIN_CONTOUR_RATIO = 0.05
    big_contours = [c for c in contours if cv2.contourArea(c) > frame_area * MIN_CONTOUR_RATIO]

    if not big_contours:
        _frames_since_detect += 1
        if _last_overlay is not None and _frames_since_detect <= _MAX_STALE_FRAMES:
            lh, lw = _last_overlay.shape[:2]
            if (lh, lw) == (h, w):
                return _last_overlay.copy()
        cv2.putText(img, "No cloth contour detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img

    main_contour = max(big_contours, key=cv2.contourArea)
    cv2.drawContours(img, [main_contour], -1, (0,0,255), 2)

    # =========================
    # RUN YOLO POSE
    # =========================
    results = model.predict(img, task="pose", verbose=False)

    if not len(results) or not len(results[0].keypoints):
        _frames_since_detect += 1
        if _last_overlay is not None and _frames_since_detect <= _MAX_STALE_FRAMES:
            lh, lw = _last_overlay.shape[:2]
            if (lh, lw) == (h, w):
                return _last_overlay.copy()
        cv2.putText(img, "No YOLO keypoints detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img

    r = results[0]
    idx = int(np.argmax(r.boxes.conf.cpu().numpy())) if len(r.boxes) else 0
    P = r.keypoints[idx].xy[0].cpu().numpy()
    P = [(int(x), int(y)) for (x, y) in P]

    # Map YOLO indices to measurement points
    model_points = {
        "neck_top_left": P[NECK_TL],  # Left top neck
        "neck_top_right": P[NECK_TR],  # Right top neck
        "neck_left": P[NECK_L],  # Left neckline
        "neck_right": P[NECK_R],  # Right neckline
        "neck_center": (
            int((P[NECK_L][0] + P[NECK_R][0]) / 2),
            int((P[NECK_L][1] + P[NECK_R][1]) / 2)
        ),
        "left_shoulder": P[SHOULDER_L],
        "right_shoulder": P[SHOULDER_R],
        "left_pit": P[ARMPIT_L],
        "right_pit": P[ARMPIT_R],
        "hem_left": P[HEM_L],
        "hem_right": P[HEM_R],
        "hem_center": (
            int((P[HEM_L][0] + P[HEM_R][0]) / 2),
            int((P[HEM_L][1] + P[HEM_R][1]) / 2)
        ),
        "sleeve_left_end": P[SLEEVE_TIP_L],
        "sleeve_right_end": P[SLEEVE_TIP_R]
    }

    # Draw original model points
    for name, pt in model_points.items():
        cv2.circle(img, pt, 5, (255,255,255), -1)
        cv2.putText(img, name, (pt[0]+5, pt[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

    # Snap to contour
    snapped = {k: snap_to_contour(np.array(v), main_contour) for k,v in model_points.items()}

    for p in snapped.values():
        cv2.circle(img, tuple(map(int,p)), 4, (255,0,255), -1)

    # =========================
    # Measurements
    # =========================
    raw_measurements = {
        "Shoulder Width": dist_cm(snapped["neck_left"],snapped["neck_right"], pixel_cm_ratio),
        "Chest Width": dist_cm(snapped["left_pit"], snapped["right_pit"], pixel_cm_ratio),
        "Hem Width": contour_distance(main_contour, snapped["hem_left"], snapped["hem_right"]) / pixel_cm_ratio,
        "Sleeve Length": contour_distance(main_contour, snapped["left_shoulder"],snapped["sleeve_left_end"]) / pixel_cm_ratio,
        "tshirt Height": dist_cm(snapped["neck_center"],snapped["hem_center"], pixel_cm_ratio),
    }

    # Median + EMA smoothing
    final_measurements = {}
    for name, val in raw_measurements.items():
        if val < 0 or val > 200:
            continue

        if name not in measurement_history:
            measurement_history[name] = []

        measurement_history[name].append(val)
        if len(measurement_history[name]) > HISTORY_SIZE:
            measurement_history[name].pop(0)

        median_val = np.median(measurement_history[name])

        if name not in smoothed_measurements:
            smoothed_measurements[name] = median_val
        else:
            smoothed_measurements[name] = (
                SMOOTHING_FACTOR * median_val +
                (1 - SMOOTHING_FACTOR) * smoothed_measurements[name]
            )

        final_measurements[name] = smoothed_measurements[name]




    # =========================
    # HELPER FUNCTION TO DRAW CONTOUR PATH
    # =========================
    def draw_contour_path(img, contour, p1, p2, color, thickness=2):
        """Draw a path along the contour between two points"""
        contour_pts = contour[:, 0]
        n = len(contour_pts)
        
        # Find closest contour points
        i1 = np.argmin(np.linalg.norm(contour_pts - p1, axis=1))
        i2 = np.argmin(np.linalg.norm(contour_pts - p2, axis=1))
        
        if i1 == i2:
            return
        
        if i1 > i2:
            i1, i2 = i2, i1
        
        # Calculate both path distances
        d1 = sum(np.linalg.norm(contour_pts[i] - contour_pts[i+1]) for i in range(i1, i2))
        d2 = 0.0
        for i in range(i2, n-1):
            d2 += np.linalg.norm(contour_pts[i] - contour_pts[i+1])
        for i in range(0, i1):
            d2 += np.linalg.norm(contour_pts[i] - contour_pts[i+1])
        d2 += np.linalg.norm(contour_pts[-1] - contour_pts[0])
        
        # Draw the shorter path
        if d1 <= d2:
            # Draw from i1 to i2
            for i in range(i1, i2):
                cv2.line(img, tuple(contour_pts[i]), tuple(contour_pts[i+1]), color, thickness)
        else:
            # Draw from i2 around to i1
            for i in range(i2, n-1):
                cv2.line(img, tuple(contour_pts[i]), tuple(contour_pts[i+1]), color, thickness)
            for i in range(0, i1):
                cv2.line(img, tuple(contour_pts[i]), tuple(contour_pts[i+1]), color, thickness)
            cv2.line(img, tuple(contour_pts[-1]), tuple(contour_pts[0]), color, thickness)


    # =========================
    # Perimeter (yellow)
    # Draw the perimeter of the T-shirt
    perimeter_points = [tuple(p[0]) for p in main_contour]
    cv2.polylines(img, [np.array(perimeter_points)], True, (255, 255, 0), 2)

    # =========================
    # DRAW MEASUREMENTS LINES
    # =========================
    # Shoulder Width (blue)
    cv2.line(img, snapped["neck_left"], snapped["neck_right"], (255, 0, 0), 2)
    # Chest Width (green)
    cv2.line(img, snapped["left_pit"], snapped["right_pit"], (0, 255, 0), 2)

    # Hem Width (red)
    draw_contour_path(img, main_contour, snapped["hem_left"], snapped["hem_right"], (0, 0, 255), 3)

    # Sleeve Length (purple)
    draw_contour_path(img, main_contour, snapped["left_shoulder"], snapped["sleeve_left_end"], (255, 0, 255), 3)

    # tshirt height (green)
    cv2.line(img, snapped["neck_center"], snapped["hem_center"], (0, 255, 0), 2)

    y_text = 20  # Initialize y_text
    total_perimeter = cv2.arcLength(main_contour, True) / pixel_cm_ratio
    cv2.putText(img, f"Perimeter: {total_perimeter:.1f} cm",
                (20, y_text),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255,255,255), 2)
    y_text += 25

    # =========================
    # Display measurements on screen
    for name, val in final_measurements.items():
        cv2.putText(img, f"{name}: {val:.1f} cm",
                    (20, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0,255,255), 2)
        y_text += 25

    # --- Cache this successfully annotated frame ---
    _last_overlay = img.copy()
    _frames_since_detect = 0

    return img



# =========================
# CAMERA LOOP
# =========================
def _parse_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def _open_capture(source):
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened() and hasattr(cv2, "CAP_AVFOUNDATION"):
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        return cap
    return cv2.VideoCapture(source)


def _apply_rotation(frame, rotate_degrees: int):
    if rotate_degrees == 0:
        return frame
    if rotate_degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotate_degrees == -90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotate_degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    raise ValueError(f"Unsupported rotate value: {rotate_degrees}")


def _resolve_model_path(user_path: Optional[str]) -> Optional[Path]:
    if user_path:
        return Path(user_path).expanduser()

    for candidate in MODEL_PATH_DEFAULTS:
        if candidate.exists():
            return candidate

    matches = sorted(Path(".").glob("*.pt"))
    if len(matches) == 1:
        return matches[0]

    return None


def _load_model(model_path: Path):
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency: ultralytics. Install it with:\n"
            "  python3 -m pip install ultralytics\n"
            "You also need opencv-contrib-python for ArUco:\n"
            "  python3 -m pip install opencv-contrib-python"
        ) from exc

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if model_path.is_dir():
        raise IsADirectoryError(
            f"Expected a .pt weights file, got a directory: {model_path}"
        )

    return YOLO(str(model_path))


def main():
    parser = argparse.ArgumentParser(
        description="Real-time T-shirt measurement using YOLO pose + ArUco scaling."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera source: integer index (0,1,2,...) or a stream URL (http/rtsp).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to YOLO pose weights (.pt). If omitted, tries common local paths.",
    )
    parser.add_argument(
        "--marker-perimeter-cm",
        type=float,
        default=26.08,
        help="Physical perimeter (cm) of your printed ArUco marker (4 * side length).",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        default=90,
        choices=[0, 90, -90, 180],
        help="Rotate frames before processing (degrees).",
    )
    parser.add_argument(
        "--display-scale",
        type=float,
        default=0.8,
        help="Scale factor for the display window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Process at most N frames then exit (useful for quick tests).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable OpenCV display windows (headless).",
    )
    parser.add_argument(
        "--show-mask",
        action="store_true",
        help="Show the threshold mask window (debug).",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Process a single image file instead of a live camera.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the annotated image (works with --image or live camera).",
    )
    args = parser.parse_args()

    global MARKER_PERIMETER_CM, model, object_detector
    MARKER_PERIMETER_CM = float(args.marker_perimeter_cm)
    if MARKER_PERIMETER_CM <= 0:
        print("❌ --marker-perimeter-cm must be > 0", file=sys.stderr)
        return 2

    init_aruco()
    object_detector = HomogeneousBgDetector(show_mask=args.show_mask)

    model_path = _resolve_model_path(args.model)
    if model_path is None:
        print(
            "❌ Model weights (.pt) not found.\n"
            "Pass --model /path/to/best.pt, or place weights in one of these locations:\n"
            + "\n".join(f"  - {p}" for p in MODEL_PATH_DEFAULTS),
            file=sys.stderr,
        )
        return 2

    try:
        model = _load_model(model_path)
    except Exception as exc:
        print(f"❌ Could not load model: {exc}", file=sys.stderr)
        return 2

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"❌ Could not read image: {args.image}", file=sys.stderr)
            return 2
        processed = process_image(img)
        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out_path), processed):
                print(f"❌ Could not write output image: {out_path}", file=sys.stderr)
                return 2
            print(f"✅ Saved: {out_path}")
        if not args.no_gui:
            cv2.imshow("T-Shirt Measurement (Q=quit)", processed)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0

    source = _parse_source(args.source)
    cap = _open_capture(source)

    if not cap.isOpened():
        print(f"❌ Could not open camera source: {args.source}", file=sys.stderr)
        return 2

    print("🎥 Camera started - YOLO real-time measurement")
    print("➡ Press Q to quit")

    frames_seen = 0
    last_processed = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = _apply_rotation(frame, args.rotate)
        processed = process_image(frame)
        last_processed = processed

        if args.display_scale != 1.0:
            processed = cv2.resize(
                processed, None, fx=args.display_scale, fy=args.display_scale
            )

        if not args.no_gui:
            cv2.imshow("T-Shirt Measurement (Q=quit)", processed)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frames_seen += 1
        if args.max_frames is not None and frames_seen >= args.max_frames:
            break

    cap.release()
    if not args.no_gui:
        cv2.destroyAllWindows()

    if args.output and last_processed is not None:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), last_processed):
            print(f"❌ Could not write output image: {out_path}", file=sys.stderr)
            return 2
        print(f"✅ Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
