import cv2
import torch
import numpy as np
from ultralytics import YOLO

# Load YOLO model
yolo_model = YOLO(r"C:\Users\sri26\OneDrive\Desktop\test\best.pt")

# Load MiDaS model
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
midas.eval()

# MiDaS transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform

# Video setup
cap = cv2.VideoCapture(r"C:\Users\sri26\OneDrive\Desktop\test\input_video.mp4")
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_depth.avi", fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

pothole_id = 0

# ===== Calibration values (you can tune these) =====
scale_factor = 2.5       # MiDaS unit → mm (adjust with real reference object)
pixel_size_mm = 0.2      # each pixel ≈ 0.2 mm (depends on camera sensor)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = yolo_model(frame)
    detections = results[0].boxes.xyxy.cpu().numpy()

    # MiDaS depth
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to("cpu")
    with torch.no_grad():
        prediction = midas(input_batch)
        depth_map = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    # Process detections
    for i, box in enumerate(detections):
        x1, y1, x2, y2 = map(int, box[:4])
        pothole_id += 1

        # Depth values inside pothole box
        pothole_depth = depth_map[y1:y2, x1:x2]

        # Convert depth to mm
        pothole_depth_mm = pothole_depth * scale_factor

        # Average depth in mm
        avg_depth_mm = np.mean(pothole_depth_mm)

        # Area in pixels → mm²
        width_px = x2 - x1
        height_px = y2 - y1
        pothole_area_mm2 = (width_px * pixel_size_mm) * (height_px * pixel_size_mm)

        # Volume ≈ avg_depth * area (mm³)
        pothole_volume_mm3 = avg_depth_mm * pothole_area_mm2

        # Round volume for display (like 370 mm³, 670 mm³)
        pothole_volume_mm3 = int(pothole_volume_mm3)

        # Draw on frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Pothole {pothole_id}: {pothole_volume_mm3} mm3",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2)

    out.write(frame)
    cv2.imshow("Pothole Depth Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
