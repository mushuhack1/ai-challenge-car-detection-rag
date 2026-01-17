from ultralytics import YOLO
import wandb

# Initialize wandb (optional but +100 points)
wandb.init(project="car-detection", name="yolov8n-indonesian-cars")

# Load pretrained model
model = YOLO('yolov8n.pt')

# Train
results = model.train(
    data='object_detection/cars.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    name='indonesian_car_detector',
    patience=10,
    save=True,
    plots=True
)

# Validate
metrics = model.val()

# Save model
model.save('models/car_detector.pt')

print(f"Training complete! mAP50: {metrics.box.map50}")
wandb.finish()