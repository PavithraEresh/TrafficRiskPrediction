# Traffic Accident Risk Prediction System

This project is a full-stack Artificial Intelligence application designed to predict and analyze the likelihood of traffic accidents. It utilizes advanced Computer Vision algorithms to extract real-world metrics from video streams and feeds them into a Machine Learning classification model to output an easy-to-read, color-coded risk assessment on a modern, dashboard-style React User Interface.

## System Architecture

The project is logically split into two main components:
1. **Frontend**: React.js / Vite web application (Port: 3000)
2. **Backend**: Python / Flask API server (Port: 5000)

---

## 🧠 How it Works

The system operates efficiently by splitting the heavy-lifting between dedicated stages: Data Acquisition, Feature Extraction, and Risk Inference.

### 1. Data Processing & Computer Vision (OpenCV)
When a user uploads a traffic video, the backend does not rely on heavy Deep Learning models (like YOLO) to keep it efficient. Instead, it relies on highly resilient contour mapping algorithms:

* **Background Subtraction (MOG2):**
  The system uses `cv2.createBackgroundSubtractorMOG2` to actively separate the static features of the video (roads, background buildings) from moving features. When moving elements are detected, they appear as "contours". By iterating across the frame timeline natively and calculating the sizes of these blobs, the script accurately establishes the **Vehicle Density** dynamically matching large traffic volumes.
  
* **Dense Optical Flow (Farneback Algorithm):**
  Using `cv2.calcOpticalFlowFarneback`, the pipeline tracks the direction and magnitude of motion between consecutive frames. By looking at the magnitude of these shifting pixels across the frame grid, the script extrapolates a scaled proxy to guess the **Average Speed** of the moving entities in real-time.

### 2. Machine Learning Pipeline (Scikit-Learn)
Instead of hardcoding simplistic `if-else` formulas, the system uses an actual Machine Learning model:

* **Random Forest Classifier:**
  Located in `model.py`, a Random Forest classifier consisting of 50 discrete decision trees is automatically trained whenever the backend boots up (if no pre-saved weights exist). 
* The training occurs on a synthesized "realistic" dataframe correlating `Vehicle Count` and `Average Speed` to three outputs: **LOW**, **MEDIUM**, and **HIGH**.
  * _Example:_ Slow speeds combined with enormous density marks a Medium risk traffic jam. Exceptionally high density driving at dangerously high speeds flags as **HIGH RISK**.

### 3. Simulation Endpoint
You can interact with the API without a video clip by pressing the **"Simulate Traffic"** button. The React frontend mathmatically generates realistic parameters randomly and posts them directly to the trained Random Forest classifier. This avoids the Computer Vision pipeline and demonstrates the pure Machine Learning component instantaneously.

---

## 💻 Installation & Setup Instructions

Follow these steps to run the stack logically on your local machine. You will need two terminal windows actively running at the same time.

### Part A: Python Backend (Flask)

1. Open a terminal and change your directory to the backend folder:
   ```bash
   cd D:\AI_Projects\TrafficRiskPrediction\backend
   ```
2. Create and activate a Virtual Environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   ```
3. Install the required Python packages:
   ```bash
   pip install flask flask-cors opencv-python numpy scikit-learn
   ```
4. Start the Application Server:
   ```bash
   python app.py
   ```
   *The Flask backend is now actively listening on `http://localhost:5000`.*

### Part B: React Frontend (Vite)

1. Open a *second* separate terminal window and switch to the frontend folder:
   ```bash
   cd D:\AI_Projects\TrafficRiskPrediction\frontend
   ```
2. Install the Node modules and dependencies (including Axios & Lucide icon packs):
   ```bash
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```
   *The stunning UI dashboard is now actively hosted on `http://localhost:3000`.*

---

## 🎯 Usage

1. Open your browser and navigate to `http://localhost:3000`.
2. To test the video pipeline, drag and drop an `.mp4` into the dedicated upload zone and click **Analyze Video**.
3. To test the Machine Learning pipeline independently, simply press **Simulate Traffic**.
4. The system will process your query and trigger the color-coded UI badges or a Red Alert if chaotic traffic is observed.
