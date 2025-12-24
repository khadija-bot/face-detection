from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# Run detection on downloaded video
results = model("rename.mp4", show=True, save=True)
