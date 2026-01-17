from ultralytics import YOLO
import cv2

model = YOLO(r'D:\ai_challenge\runs\detect\indonesian_car_detector2\weights\best.pt')
# Process video
results = model.predict(
    source=r'D:\ai_challenge\results\test_video.mp4',
    save=True,
    conf=0.25
)

print("Video detection complete! Check runs/detect/predict/")