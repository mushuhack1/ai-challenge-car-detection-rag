import os
import shutil
from pathlib import Path
import random

def split_dataset(data_dir, train_ratio=0.8):
    data_dir = Path(data_dir)
    train_dir = data_dir.parent / 'train'
    val_dir = data_dir.parent / 'val'
    
    for class_name in os.listdir(data_dir):
        class_path = data_dir / class_name
        if not class_path.is_dir():
            continue
            
        # Create train/val directories
        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (val_dir / class_name).mkdir(parents=True, exist_ok=True)
        
        # Get all images
        images = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png'))
        random.shuffle(images)
        
        # Split
        split_idx = int(len(images) * train_ratio)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Copy files
        for img in train_images:
            shutil.copy(img, train_dir / class_name / img.name)
        for img in val_images:
            shutil.copy(img, val_dir / class_name / img.name)
    
    print(f"Dataset split complete!")
    print(f"Train: {train_dir}")
    print(f"Val: {val_dir}")

split_dataset('classifier/data')