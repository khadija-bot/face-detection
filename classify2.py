from ultralytics import YOLO
import glob

model = YOLO("yolov8n-cls.pt")

# Run classification on all .jpg images in a folder
images = glob.glob("*.jpg")
results = model(images, show=True)
