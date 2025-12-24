from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

# Predict pose on image
results = model("yolo1.jpg", show=True)
results[0].save("pose1_result.jpg")
