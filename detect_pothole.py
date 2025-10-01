import cv2
import numpy as np
import os
import torch
from ultralytics import YOLO
from collections import deque

# ---------------------------
# Load YOLO Model
# ---------------------------
print(" Current working directory:", os.getcwd())


# Load model and class names
model = YOLO(r"C:\Users\sri26\OneDrive\Desktop\test\best.pt")
class_names = model.names

# Open video file
cap = cv2.VideoCapture(r"C:\Users\sri26\OneDrive\Desktop\test\input_video.mp4")
count = 0

# Create output folder
output_dir = r"C:\Users\sri26\OneDrive\Desktop\test\frames_output"
os.makedirs(output_dir, exist_ok=True)

while True:
    ret, img = cap.read()
    if not ret:
        break
    count += 1
    if count % 3 != 0:
        continue

    img = cv2.resize(img, (1020, 500))
    h, w, _ = img.shape

    results = model.predict(img, verbose=False)
    print(f" Prediction done for frame {count}")

    for r in results:
        boxes = r.boxes
        masks = r.masks

        if masks is not None:
            masks = masks.data.cpu().numpy()

            for seg, box in zip(masks, boxes):
                seg = seg.astype(np.uint8)

    # Resize mask to match frame size
                seg = cv2.resize(seg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

                color_mask = np.zeros_like(img, dtype=np.uint8)
                color_mask[seg == 1] = (0, 0, 255)
                img = cv2.addWeighted(img, 1, color_mask, 0.5, 0)
        
                contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    d = int(box.cls)
                    c = class_names[d]
                    x, y, x1, y1 = cv2.boundingRect(contour)
                    cv2.polylines(img, [contour], True, (0, 0, 255), 2)
                    cv2.putText(img, c, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


    # Save each processed frame as an image file
    frame_path = os.path.join(output_dir, f"frame_{count}.jpg")
    cv2.imwrite(frame_path, img)

cap.release()
print(" All frames saved.")

model = YOLO(r"C:\Users\sri26\OneDrive\Desktop\test\best.pt")
class_names = model.names

# ---------------------------
# Load MiDaS Model for Depth
# ---------------------------
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform
midas.eval()

# ---------------------------
# Video Input & Output
# ---------------------------
cap = cv2.VideoCapture(r"C:\Users\sri26\OneDrive\Desktop\test\p.mp4")
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output.avi", fourcc, 20.0, (1020, 500))

count = 0
next_id = 1
pothole_tracks = {}   # {id: (cx, cy)}
history = deque(maxlen=50)

while True:
    ret, img = cap.read()
    if not ret:
        break
    count += 1
    if count % 3 != 0:
        continue

    img = cv2.resize(img, (1020, 500))
    h, w, _ = img.shape

    # ---------------------------
    # Get depth map from MiDaS
    # ---------------------------
    input_batch = transform(img).to("cpu")

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
    depth_map = prediction.cpu().numpy()

    # ---------------------------
    # YOLO Detection
    # ---------------------------
    results = model.predict(img, verbose=False)

    for r in results:
        boxes = r.boxes
        masks = r.masks

        if masks is not None:
            masks = masks.data.cpu().numpy()

            for seg, box in zip(masks, boxes):
                seg = seg.astype(np.uint8)

                # Resize mask
                seg = cv2.resize(seg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

                # Depth calculation inside mask
                pothole_depth_values = depth_map[seg == 1]
                avg_depth = np.mean(pothole_depth_values) if len(pothole_depth_values) > 0 else 0

                # Get bounding box & centroid
                x, y, x1, y1 = cv2.boundingRect(seg)
                cx, cy = int((x + x1) / 2), int((y + y1) / 2)

                # Assign ID using centroid tracking
                assigned_id = None
                for pid, (px, py) in pothole_tracks.items():
                    if np.hypot(cx - px, cy - py) < 50:  # threshold distance
                        assigned_id = pid
                        pothole_tracks[pid] = (cx, cy)
                        break
                if assigned_id is None:
                    assigned_id = next_id
                    pothole_tracks[assigned_id] = (cx, cy)
                    next_id += 1

                # Draw results
                cv2.polylines(img, [cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]], True, (0, 0, 255), 2)
                cv2.putText(img, f"Pothole #{assigned_id}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(img, f"Depth: {avg_depth:.2f}", (x, y1 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Save processed frame
    out.write(img)

cap.release()
out.release()
print("✅ Video saved as output.avi")