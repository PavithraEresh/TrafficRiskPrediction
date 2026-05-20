import cv2
import numpy as np

def process_video_simulate(video_path):
    """
    Processes a video file to estimate TOTAL vehicles over the entire duration and avg speed.
    This provides a 'realistic' approximation by using Background Subtraction (MOG2)
    for moving objects and Optical Flow for motion (speed proxy), extrapolating
    for long cumulative videos.
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None, None
        
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)
    
    total_frames_in_video = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
        
    duration_in_seconds = total_frames_in_video / fps if total_frames_in_video > 0 else 10.0
    
    # To process a 5 minute video quickly, we will sample evenly
    # Process max 150 frames to be fast on the backend.
    max_samples = 150
    step = int(total_frames_in_video / max_samples) if total_frames_in_video > max_samples else 1
    
    frame_count = 0
    total_cars_snapshots = 0
    total_speed = 0.0
    
    ret, prev_frame = cap.read()
    if not ret:
        return None, None
        
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.resize(prev_gray, (640, 480))
    
    current_frame_idx = 0
    
    while cap.isOpened() and frame_count < max_samples:
        current_frame_idx += step
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
        
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (640, 480))
        
        # 1. Detect Moving Objects (Snapshot Density)
        fg_mask = back_sub.apply(gray)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        cars_in_frame = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 400: # Threshold for vehicle size
                cars_in_frame += 1
                
        total_cars_snapshots += cars_in_frame
        
        # 2. Estimate Speed via Dense Optical Flow
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        moving_pixels = mag[mag > 2.0]
        if len(moving_pixels) > 0:
            avg_magnitude = np.mean(moving_pixels)
            speed_kmh = avg_magnitude * 12.0 
            total_speed += speed_kmh
            
        prev_gray = gray
        frame_count += 1
        
    cap.release()
    
    if frame_count == 0:
        return 0, 0
        
    avg_cars_per_frame = (total_cars_snapshots / frame_count) + 1
    avg_speed = int(total_speed / frame_count) if total_speed > 0 else 0
    
    # 3. Extrapolate total vehicles realistically for the entire video clip duration!
    # Assume a car takes roughly 2.5 seconds to pass through the camera field of view.
    # Total vehicles = average density on screen * (duration / 2.5)
    estimated_total_vehicles = int(avg_cars_per_frame * (duration_in_seconds / 2.5))
    
    if estimated_total_vehicles < int(avg_cars_per_frame):
        estimated_total_vehicles = int(avg_cars_per_frame)
        
    return estimated_total_vehicles, avg_speed
