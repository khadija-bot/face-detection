from ultralytics import YOLO

# Load pretrained classification model
model = YOLO("yolov8n-cls.pt")

# Predict image class
results = model("yolo1.jpg", show=True)
print(results[0].probs.top5)
