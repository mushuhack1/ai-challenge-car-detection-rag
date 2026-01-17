from ultralytics import YOLO
from pathlib import Path
import cv2

# Load pretrained YOLO
model = YOLO('yolov8n.pt')

# Auto-detect cars in images
image_dir = Path('object_detection/data/images')
label_dir = Path('object_detection/data/labels')
label_dir.mkdir(exist_ok=True)

for img_path in image_dir.glob('*.jpg'):
    results = model(img_path)
    
    # Save YOLO format labels
    with open(label_dir / f"{img_path.stem}.txt", 'w') as f:
        for result in results:
            boxes = result.boxes
            for box in boxes:
                if int(box.cls) == 2:  # car class in COCO
                    # YOLO format: class x_center y_center width height
                    x1, y1, x2, y2 = box.xyxy[0]
                    img = cv2.imread(str(img_path))
                    h, w = img.shape[:2]
                    
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    width = (x2 - x1) / w
                    height = (y2 - y1) / h
                    
                    f.write(f"0 {x_center} {y_center} {width} {height}\n")

print("Auto-annotation complete!")