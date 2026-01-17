from ultralytics import YOLO
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import cv2

# Load models
detector = YOLO(r'runs\detect\indonesian_car_detector2\weights\best.pt')
classifier = models.resnet50()
classifier.fc = torch.nn.Linear(classifier.fc.in_features, 5)
classifier.load_state_dict(torch.load('models/car_classifier_resnet.pt'))
classifier.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
classifier = classifier.to(device)

# Transform
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class_names = ['Hatchback', 'MPV', 'SUV', 'Sedan', 'Truck']

# Process video
cap = cv2.VideoCapture('results/test_video.mp4')
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('results/output_classified.mp4', fourcc, 30.0, 
                      (int(cap.get(3)), int(cap.get(4))))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Detect cars
    results = detector(frame)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Crop car
            car_crop = frame[y1:y2, x1:x2]
            car_pil = Image.fromarray(cv2.cvtColor(car_crop, cv2.COLOR_BGR2RGB))
            
            # Classify
            car_tensor = transform(car_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                output = classifier(car_tensor)
                _, pred = torch.max(output, 1)
                car_type = class_names[pred.item()]
            
            # Draw
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, car_type, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    out.write(frame)

cap.release()
out.release()
print("Integrated pipeline complete! Check results/output_classified.mp4")