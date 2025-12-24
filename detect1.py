from ultralytics import YOLO

# Load the YOLO detection model
model = YOLO("yolov8n.pt")

# Run detection on a sample image
results = model("yolo1.jpg", show=True)

# Save results
results[0].save("detect1_result.jpg")
 