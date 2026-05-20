from flask import Flask, request, jsonify, Response, send_from_directory
from flask_cors import CORS
from collections import deque

import cv2
import numpy as np
import os

# ==========================================
# CREATE FLASK APP (IMPORTANT FIRST LINE FIX)
# ==========================================
app = Flask(__name__)
CORS(app)

# ==========================================
# FOLDERS
# ==========================================
VIDEO_FOLDER = "accident_videos"
IMAGE_FOLDER = "accident_images"

os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)

# ==========================================
# GLOBAL DATA
# ==========================================
latest_data = {
    "vehicles": 0,
    "status": "NO DATA",
    "area": "live_camera",
    "alert": "NONE"
}

latest_frame = None
traffic_history = deque(maxlen=20)

# cumulative count
total_vehicles = 0

# ==========================================
# HOME
# ==========================================
@app.route("/")
def home():
    return jsonify({"message": "🚦 Traffic AI Backend Running"})

# ==========================================
# UPDATE DATA FROM CAMERA
# ==========================================
@app.route("/update", methods=["POST"])
def update():

    global latest_data, total_vehicles

    data = request.get_json()

    if not data:
        return jsonify({
            "success": False,
            "message": "No data received"
        }), 400

    current_vehicles = data.get("vehicles", 0)

    latest_data["vehicles"] = current_vehicles
    latest_data["status"] = data.get("status", "UNKNOWN")
    latest_data["area"] = data.get("area", "live_camera")
    latest_data["alert"] = data.get("alert", "NONE")

    # total vehicle counter
    total_vehicles += current_vehicles

    traffic_history.append({
        "vehicles": current_vehicles,
        "status": latest_data["status"]
    })

    return jsonify({
        "success": True,
        "message": "Live data updated successfully"
    })

# ==========================================
# FRAME RECEIVER
# ==========================================
@app.route("/frame", methods=["POST"])
def frame():

    global latest_frame

    file = request.files.get("frame")

    if file:
        npimg = np.frombuffer(file.read(), dtype=np.uint8)
        latest_frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    return "OK"

# ==========================================
# LIVE VIDEO STREAM
# ==========================================
def generate_frames():

    global latest_frame

    while True:

        if latest_frame is None:
            continue

        _, buffer = cv2.imencode(".jpg", latest_frame)
        frame = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               frame + b"\r\n")


@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# ==========================================
# PREDICT API
# ==========================================
@app.route("/predict", methods=["GET"])
def predict():

    return jsonify({
        "vehicles": latest_data["vehicles"],
        "status": latest_data["status"],
        "area": latest_data["area"],
        "alert": latest_data["alert"],
        "result": f"{latest_data['status']} (Vehicles: {latest_data['vehicles']})"
    })

# ==========================================
# TRAFFIC HISTORY
# ==========================================
@app.route("/history", methods=["GET"])
def history():
    return jsonify(list(traffic_history))

# ==========================================
# TOTAL VEHICLES
# ==========================================
@app.route("/total", methods=["GET"])
def total():
    return jsonify({
        "total_vehicles": total_vehicles
    })

# ==========================================
# ACCIDENT HISTORY
# ==========================================
@app.route("/accidents", methods=["GET"])
def accidents():

    history = []
    videos = sorted(os.listdir(VIDEO_FOLDER), reverse=True)

    for file in videos:
        if file.endswith(".mp4"):

            filename = file.replace(".mp4", "")

            history.append({
                "time": filename,
                "video": f"http://127.0.0.1:5000/accident_videos/{file}",
                "image": f"http://127.0.0.1:5000/accident_images/{filename}.jpg"
            })

    return jsonify(history)

# ==========================================
# SERVE VIDEO
# ==========================================
@app.route("/accident_videos/<filename>")
def serve_video(filename):
    return send_from_directory(VIDEO_FOLDER, filename)

# ==========================================
# SERVE IMAGE
# ==========================================
@app.route("/accident_images/<filename>")
def serve_image(filename):
    return send_from_directory(IMAGE_FOLDER, filename)

# ==========================================
# RUN SERVER
# ==========================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)