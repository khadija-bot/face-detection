from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

# Run live pose detection from webcam
model.predict(source=0, show=True)
# For video file input, use: model.predict(source="video.mp4", show=True)