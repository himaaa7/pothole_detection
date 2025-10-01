import cv2
import torch
import numpy as np
from ultralytics import YOLO


yolo_model = YOLO(r"C:\Users\sri26\OneDrive\Desktop\test\best.pt")

#  MiDaS model
midas = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
midas.eval()

# MiDaS transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.dpt_transform

#  video
cap = cv2.VideoCapture(r"C:\Users\sri26\OneDrive\Desktop\test\input_video.mp4")
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter("output_depth.avi", fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

pothole_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = yolo_model(frame)
    detections = results[0].boxes.xyxy.cpu().numpy()

    #MiDaS depth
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

        #  depth values inside pothole box
        pothole_depth = depth_map[y1:y2, x1:x2]
        avg_depth = np.mean(pothole_depth)

        #  frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Pothole {pothole_id} Depth: {avg_depth:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 2)

    out.write(frame)
    cv2.imshow("Pothole Depth Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
out.release()
cv2.destroyAllWindows()
