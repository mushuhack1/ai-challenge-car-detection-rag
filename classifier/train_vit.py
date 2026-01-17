import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from pathlib import Path
import wandb

wandb.init(project="car-classifier", name="vit")

class CarDataset(Dataset):
    def __init__(self, data_dir, processor):
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.images = []
        self.labels = []
        self.class_names = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])
        
        for idx, class_name in enumerate(self.class_names):
            class_path = self.data_dir / class_name
            for img_path in class_path.glob('*.*'):
                self.images.append(img_path)
                self.labels.append(idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs['pixel_values'].squeeze(), self.labels[idx]

# Load processor and model
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224',
    num_labels=5,
    ignore_mismatched_sizes=True
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Datasets
train_dataset = CarDataset('classifier/train', processor)
val_dataset = CarDataset('classifier/val', processor)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)

# Training
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

best_acc = 0
for epoch in range(10):
    model.train()
    train_loss = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(pixel_values=images).logits
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    # Validation
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(pixel_values=images).logits
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_acc = 100 * correct / total
    avg_loss = train_loss / len(train_loader)
    
    print(f'Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Acc={val_acc:.2f}%')
    wandb.log({'epoch': epoch, 'loss': avg_loss, 'val_acc': val_acc})
    
    if val_acc > best_acc:
        best_acc = val_acc
        model.save_pretrained('models/car_classifier_vit')

print(f'Best Val Accuracy: {best_acc:.2f}%')
wandb.finish()