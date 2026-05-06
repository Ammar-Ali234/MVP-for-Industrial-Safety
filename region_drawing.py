"""
640x640 REGION DRAWING TOOL
---------------------------

Features:
- Load first frame from video
- Fixed 640x640 window
- Draw 4-point polygon region
- Region gets filled with transparent color
- Save region points to JSON

Controls:
---------
LEFT CLICK   -> Add point
RIGHT CLICK  -> Undo last point
ENTER        -> Save region (needs 4 points)
C            -> Clear current drawing
S            -> Save JSON
Q            -> Quit

Requirements:
-------------
pip install opencv-python numpy
"""

import cv2
import json
import numpy as np

# =========================================================
# CONFIG
# =========================================================

VIDEO_PATH = r"Videos\\video2.mp4"

OUTPUT_JSON = "video2.json"

WINDOW_SIZE = 640

# =========================================================
# GLOBALS
# =========================================================

drawing_points = []

saved_regions = []

frame = None

display_frame = None

# =========================================================
# MOUSE CALLBACK
# =========================================================

def mouse_callback(event, x, y, flags, param):

    global drawing_points

    # -----------------------------------------------------
    # LEFT CLICK -> ADD POINT
    # -----------------------------------------------------

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(drawing_points) < 4:

            drawing_points.append((x, y))

            print(f"Added point: {(x, y)}")

        else:

            print("Only 4 points allowed.")

    # -----------------------------------------------------
    # RIGHT CLICK -> REMOVE LAST POINT
    # -----------------------------------------------------

    elif event == cv2.EVENT_RBUTTONDOWN:

        if len(drawing_points) > 0:

            removed = drawing_points.pop()

            print(f"Removed point: {removed}")

# =========================================================
# REDRAW FUNCTION
# =========================================================

def redraw():

    global display_frame

    display_frame = frame.copy()

    overlay = display_frame.copy()

    # =====================================================
    # DRAW SAVED REGIONS
    # =====================================================

    for idx, region in enumerate(saved_regions):

        pts = np.array(region, np.int32)

        # -------------------------------------------------
        # FILLED TRANSPARENT REGION
        # -------------------------------------------------

        cv2.fillPoly(
            overlay,
            [pts],
            (0, 255, 255)
        )

        # border
        cv2.polylines(
            display_frame,
            [pts],
            True,
            (0, 255, 0),
            2
        )

        # label
        center_x = int(np.mean(pts[:, 0]))
        center_y = int(np.mean(pts[:, 1]))

        cv2.putText(
            display_frame,
            f"Region {idx+1}",
            (center_x - 40, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # transparency blend
    cv2.addWeighted(
        overlay,
        0.3,
        display_frame,
        0.7,
        0,
        display_frame
    )

    # =====================================================
    # DRAW CURRENT POINTS
    # =====================================================

    for point in drawing_points:

        cv2.circle(
            display_frame,
            point,
            5,
            (0, 0, 255),
            -1
        )

    # =====================================================
    # DRAW TEMP POLYGON
    # =====================================================

    if len(drawing_points) >= 2:

        for i in range(len(drawing_points) - 1):

            cv2.line(
                display_frame,
                drawing_points[i],
                drawing_points[i + 1],
                (255, 0, 0),
                2
            )

    # close polygon preview
    if len(drawing_points) == 4:

        cv2.line(
            display_frame,
            drawing_points[-1],
            drawing_points[0],
            (255, 0, 0),
            2
        )

    # =====================================================
    # SHOW POINT NUMBERS
    # =====================================================

    for idx, point in enumerate(drawing_points):

        cv2.putText(
            display_frame,
            str(idx + 1),
            (point[0] + 10, point[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # =====================================================
    # HELP TEXT
    # =====================================================

    instructions = [
        "LEFT CLICK  : Add point",
        "RIGHT CLICK : Undo point",
        "ENTER       : Save region",
        "C           : Clear drawing",
        "S           : Save JSON",
        "Q           : Quit"
    ]

    y = 25

    for text in instructions:

        cv2.putText(
            display_frame,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        y += 28

# =========================================================
# LOAD VIDEO
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("Error opening video.")
    exit()

ret, frame = cap.read()

if not ret:

    print("Could not read frame.")
    exit()

cap.release()

# =========================================================
# RESIZE TO FIXED 640x640
# =========================================================

frame = cv2.resize(
    frame,
    (WINDOW_SIZE, WINDOW_SIZE)
)

# =========================================================
# WINDOW SETUP
# =========================================================

cv2.namedWindow("Draw Region", cv2.WINDOW_NORMAL)

cv2.resizeWindow(
    "Draw Region",
    WINDOW_SIZE,
    WINDOW_SIZE
)

cv2.setMouseCallback(
    "Draw Region",
    mouse_callback
)

# =========================================================
# MAIN LOOP
# =========================================================

while True:

    redraw()

    cv2.imshow("Draw Region", display_frame)

    key = cv2.waitKey(1) & 0xFF

    # =====================================================
    # ENTER -> SAVE REGION
    # =====================================================

    if key == 13:

        if len(drawing_points) == 4:

            saved_regions.append(
                drawing_points.copy()
            )

            print("\nSaved Region:")
            print(drawing_points)

            drawing_points = []

        else:

            print("Region requires EXACTLY 4 points.")

    # =====================================================
    # CLEAR CURRENT DRAWING
    # =====================================================

    elif key == ord("c"):

        drawing_points = []

        print("Cleared current drawing.")

    # =====================================================
    # SAVE JSON
    # =====================================================

    elif key == ord("s"):

        data = {
            "window_size": WINDOW_SIZE,
            "regions": saved_regions
        }

        with open(OUTPUT_JSON, "w") as f:

            json.dump(data, f, indent=2)

        print(f"\nSaved JSON -> {OUTPUT_JSON}")

    # =====================================================
    # QUIT
    # =====================================================

    elif key == ord("q"):

        break

# =========================================================
# CLEANUP
# =========================================================

cv2.destroyAllWindows()