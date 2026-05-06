import cv2
import json
import numpy as np
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================

VIDEO_PATH = r"Videos\\video2.mp4"
OUTPUT_PATH = r"output_video2.mp4"

REGION_JSON = "video2.json"

WINDOW_SIZE = 640
MODEL_NAME = "yolo26s.pt"

CONFIDENCE = 0.1

# =========================================================
# LOAD REGION
# =========================================================

with open(REGION_JSON, "r") as f:
    data = json.load(f)

regions = data.get("regions", [])

if len(regions) < 1:
    print("❌ Need at least 1 region")
    exit()

region = np.array(regions[0], np.int32)

# =========================================================
# MODEL
# =========================================================

model = YOLO(MODEL_NAME)

# =========================================================
# VIDEO INPUT
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Error opening video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30

# =========================================================
# VIDEO WRITER
# =========================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (WINDOW_SIZE, WINDOW_SIZE)
)

# =========================================================
# HELPERS
# =========================================================

def point_in_poly(point, poly):
    return cv2.pointPolygonTest(poly, point, False) >= 0

def draw_region(frame, poly, color):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly], color)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [poly], True, color, 2)

def get_foot_point(box):
    x1, y1, x2, y2 = map(int, box)
    cx = int((x1 + x2) / 2)
    return (cx, y2)  # 👈 FOOT POSITION

# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (WINDOW_SIZE, WINDOW_SIZE))

    # =====================================================
    # DETECTION
    # =====================================================

    results = model.track(
        frame,
        persist=True,
        classes=[0],
        conf=CONFIDENCE,
        verbose=False
    )

    # =====================================================
    # DRAW REGION
    # =====================================================

    draw_region(frame, region, (0, 255, 255))

    # =====================================================
    # COUNTING
    # =====================================================

    total_people = 0
    people_in_region = 0

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()

        total_people = len(boxes)

        for box in boxes:

            foot = get_foot_point(box)

            in_region = point_in_poly(foot, region)

            # count only if FOOT is inside
            if in_region:
                people_in_region += 1

                x1, y1, x2, y2 = map(int, box)

                # draw box
                cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)

                # draw foot point
                cv2.circle(frame, foot, 5, (0,0,255), -1)

    # =====================================================
    # TOP BAR
    # =====================================================

    cv2.rectangle(frame, (0, 0), (640, 50), (255,255,255), -1)

    cv2.putText(
        frame,
        f"Total People: {total_people}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"In Region (Foot): {people_in_region}",
        (300, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2
    )

    # =====================================================
    # SAVE VIDEO
    # =====================================================

    out.write(frame)

    # =====================================================
    # SHOW
    # =====================================================

    cv2.imshow("Foot-Based Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =========================================================
# CLEANUP
# =========================================================

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Video saved to: {OUTPUT_PATH}")