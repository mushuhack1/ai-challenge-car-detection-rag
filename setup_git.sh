#!/bin/bash

echo "��� Starting AI Challenge Git Setup..."

# Create .gitignore
cat > .gitignore << 'EOF'
*.mp4
*.avi
*.pt
*.pth
*.pkl
*.bin
*/data/images/
*/data/labels/
*/data/*.json
__pycache__/
wandb/
.vscode/
.DS_Store
EOF

# Create main README
cat > README.md << 'EOF'
# AI Challenge Submission - Car Detection & RAG System

## Project Overview
Complete implementation of multi-task AI system:
1. Object Detection: YOLOv8 Indonesian car detection
2. Car Classification: ResNet50 + ViT dual models
3. RAG System: FAISS + 300 documents indexed
4. LLM Integration: Phi-2 with PII protection

## Quick Start
```bash
pip install -r requirements.txt
python object_detection/train_yolo.py
python classifier/train_resnet.py
python rag_system/llm_pipeline.py
```

## Tasks Completed
✅ Object Detection (150 pts)
✅ Car Classifier (150 pts)
✅ RAG System (150 pts)
✅ LLM Integration (150 pts)
✅ Documentation (300 pts)

## Contact
GitHub: [Your repository link]
EOF

echo "✅ Files created!"
git init
git add .
git commit -m "Initial commit: AI Challenge submission"
echo "✅ Git setup complete!"
