import torch
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO pothole detector
model_yolo = YOLO(r"C:\Users\sri26\OneDrive\Desktop\test\best.pt")
class_names = model_yolo.names

# Load MiDaS depth estimation model
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")  # faster
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device).eval()

transform = midas_transforms.dpt_transform

cap = cv2.VideoCapture(r"C:\Users\sri26\OneDrive\Desktop\test\input_video.mp4")

# Real-world scale: meters per pixel
# Example: road width = 3 meters, frame width = 1020 pixels
total_volume = 0.0
overfill_factor = 0.10      # 10% extra
density_t_per_m3 = 1.6      # gravel tonnes per cubic meter
price_per_tonne = 2000      # ₹ per tonne

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (1020, 500))
    h, w = img.shape[:2]

    scale_x = 3.0 / w   # meters per pixel along width
    scale_y = scale_x   # assume square pixels

    # ---------- STEP 1: YOLO detection ----------
    res = model_yolo.predict(img, verbose=False)[0]
    boxes, masks = res.boxes, res.masks

    # ---------- STEP 2: MiDaS depth ----------
    input_batch = transform(img).to(device)
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

    if masks is not None and len(masks.data) > 0:
        segs = masks.data.cpu().numpy()

        pothole_id = 1
        for seg, box in zip(segs, boxes):
            seg = cv2.resize(seg, (w, h))
            mask = (seg > 0.5).astype(np.uint8)

            # Find contour for bounding box
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(contour)

            # Apply mask to depth map
            masked_depth = depth_map[mask == 1]

            if masked_depth.size > 0:
                # Subdivide bounding box
                rows, cols = 2, 2  # you can change to 3x3, etc.
                sub_w, sub_h = bw // cols, bh // rows

                for i in range(rows):
                    for j in range(cols):
                        sx1 = x + j * sub_w
                        sy1 = y + i * sub_h
                        sx2 = sx1 + sub_w
                        sy2 = sy1 + sub_h

                        # Subdivision mask
                        sub_mask = np.zeros_like(mask)
                        sub_mask[sy1:sy2, sx1:sx2] = mask[sy1:sy2, sx1:sx2]

                        sub_depth = depth_map[sub_mask == 1]

                        if sub_depth.size > 0:
                            mean_d = np.mean(sub_depth)

                            # Draw rectangle for subdivision
                            cv2.rectangle(img, (sx1, sy1), (sx2, sy2), (0, 255, 0), 1)
                            cv2.putText(img,
                                        f"{mean_d:.2f}",
                                        (sx1 + 5, sy1 + 15),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.4, (0, 255, 255), 1)

                            # 🔹 Volume calculation
                            real_w = sub_w * scale_x
                            real_h = sub_h * scale_y
                            real_d = mean_d  # normalized depth; multiply by max depth in meters if known
                            sub_volume = real_w * real_h * real_d
                            total_volume += sub_volume

                # Draw pothole outline
                cv2.polylines(img, [contour], True, (0, 0, 255), 2)
                cv2.putText(img, f"Pothole {pothole_id}", (x, max(0, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                pothole_id += 1

    cv2.imshow("Pothole Subdivision Depth", img)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ---------- STEP 4: Gravel and cost estimation ----------
V_needed = total_volume * (1 + overfill_factor)
mass_tonnes = V_needed * density_t_per_m3
cost = mass_tonnes * price_per_tonne

print(f"Total pothole volume (m³): {total_volume:.3f}")
print(f"Gravel volume needed with overfill (m³): {V_needed:.3f}")
print(f"Gravel mass (tonnes): {mass_tonnes:.2f}")
print(f"Estimated material cost (₹): {cost:.2f}")
