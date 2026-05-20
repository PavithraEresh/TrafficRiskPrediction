from ultralytics import YOLO
import cv2
import requests
import os
from datetime import datetime

# =========================================
# CONFIG
# =========================================
FLASK_URL = "http://127.0.0.1:5000"
AREA = "live_camera"

# Create folders automatically
os.makedirs("accident_videos", exist_ok=True)
os.makedirs("accident_images", exist_ok=True)

# =========================================
# LOAD YOLO MODEL
# =========================================
model = YOLO("yolov8s.pt")

# =========================================
# OPEN CAMERA
# =========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

print("✅ Live detection started")

# =========================================
# VARIABLES
# =========================================
prev_gray = None
prev_vehicle_count = 0

# Video recording variables
recording = False
video_writer = None
record_start_time = None

# =========================================
# VEHICLE DETECTION FUNCTION
# =========================================
def detect_vehicles(results, frame):

    vehicle_count = 0
    boxes = []

    for r in results:

        if r.boxes is not None:

            for box in r.boxes:

                cls = int(box.cls[0])
                name = model.names[cls]

                if name in ["car", "bus", "truck", "motorcycle"]:

                    vehicle_count += 1

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    boxes.append((x1, y1, x2, y2))

                    # Draw vehicle box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        name,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

    return vehicle_count, boxes


# =========================================
# MAIN LOOP
# =========================================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(frame, (640, 480))

    # =========================================
    # YOLO DETECTION
    # =========================================
    results = model(frame, conf=0.25)

    vehicle_count, boxes_list = detect_vehicles(
        results,
        frame
    )

    # =========================================
    # MOTION DETECTION
    # =========================================
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    sudden_change = False

    if prev_gray is not None:

        diff = cv2.absdiff(prev_gray, gray)

        motion = diff.sum()

        if motion > 800000:
            sudden_change = True

    prev_gray = gray

    # =========================================
    # COLLISION DETECTION
    # =========================================
    collision = False

    for i in range(len(boxes_list)):

        for j in range(i + 1, len(boxes_list)):

            x1, y1, x2, y2 = boxes_list[i]
            x3, y3, x4, y4 = boxes_list[j]

            overlap = (
                x1 < x4 and
                x2 > x3 and
                y1 < y4 and
                y2 > y3
            )

            if overlap:
                collision = True
                break

    # =========================================
    # SUDDEN STOP DETECTION
    # =========================================
    sudden_stop = (
        prev_vehicle_count > 5 and
        vehicle_count <= 2
    )

    prev_vehicle_count = vehicle_count

    # =========================================
    # RISK STATUS
    # =========================================
    if collision:

        status = "ACCIDENT DETECTED 🚨"

    elif sudden_change:

        status = "SUDDEN MOVEMENT ALERT ⚠️"

    elif sudden_stop:

        status = "POSSIBLE ACCIDENT ⚠️"

    elif vehicle_count > 12:

        status = "HIGH RISK"

    elif vehicle_count > 7:

        status = "MEDIUM RISK"

    elif vehicle_count > 3:

        status = "LOW RISK"

    else:

        status = "SAFE"

    # =========================================
    # ALERT SYSTEM
    # =========================================
    if "ACCIDENT" in status:

        alert = "🚑 AMBULANCE + 🚓 POLICE DISPATCHED"

    elif "HIGH" in status:

        alert = "🚓 TRAFFIC CONTROL ALERT"

    elif "SUDDEN" in status:

        alert = "⚠ MONITOR AREA"

    else:

        alert = "NONE"

    # =========================================
    # AUTO ACCIDENT RECORDING
    # =========================================
    current_time = datetime.now()

    # Start recording
    if "ACCIDENT" in status and not recording:

        recording = True

        record_start_time = current_time

        filename = current_time.strftime(
            "%Y%m%d_%H%M%S"
        )

        # File paths
        video_path = (
            f"accident_videos/{filename}.mp4"
        )

        image_path = (
            f"accident_images/{filename}.jpg"
        )

        # Save image
        cv2.imwrite(image_path, frame)

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        video_writer = cv2.VideoWriter(
            video_path,
            fourcc,
            20.0,
            (640, 480)
        )

        print("🚨 Accident Recording Started")

    # Write video frames
    if recording:

        video_writer.write(frame)

        elapsed_time = (
            current_time - record_start_time
        ).seconds

        # Stop recording after 15 seconds
        if elapsed_time >= 15:

            recording = False

            video_writer.release()

            print("✅ Accident Video Saved")

    # =========================================
    # SEND DATA TO BACKEND
    # =========================================
    try:

        requests.post(
            f"{FLASK_URL}/update",

            json={
                "vehicles": vehicle_count,
                "status": status,
                "area": AREA,
                "alert": alert
            },

            timeout=1
        )

        # Send live frame
        _, img_encoded = cv2.imencode(
            '.jpg',
            frame
        )

        requests.post(
            f"{FLASK_URL}/frame",

            files={
                "frame": img_encoded.tobytes()
            },

            timeout=1
        )

    except Exception as e:

        print("❌ Backend Error:", e)

    # =========================================
    # DISPLAY UI
    # =========================================
    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        status,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        alert,
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Recording indicator
    if recording:

        cv2.putText(
            frame,
            "REC ●",
            (520, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    # Show window
    cv2.imshow(
        "Traffic AI Detection",
        frame
    )

    # Exit button
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================================
# CLEANUP
# =========================================
cap.release()

if video_writer is not None:
    video_writer.release()

cv2.destroyAllWindows()