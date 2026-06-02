from ultralytics import YOLO
import os

# 1. Load the YOLO Model
# 'yolov8n.pt' is the standard pretrained model
model = YOLO('yolov8n.pt')
import os
import shutil
from ultralytics import YOLO

# --- STEP 1: CREATE FOLDERS ---
def create_folders():
    folders = [
        "dataset/train/images",
        "dataset/train/labels",
        "dataset/valid/images",
        "dataset/valid/labels",
        "dataset/test/images",
        "dataset/test/labels"
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    print("✓ Folders created/verified.")

# Run the folder creation
create_folders()

# --- STEP 2: TRAIN MODEL ---
print("Loading YOLOv8n model...")
model = YOLO('yolov8n.pt')

# Check if data.yaml exists
data_path = 'dataset/data.yaml'
if not os.path.exists(data_path):
    print(f"❌ ERROR: {data_path} not found!")
    print("Please create 'dataset/data.yaml' and put your data in the folders.")
else:
    print("Starting training...")
    results = model.train(
        data=data_path,
        epochs=50,
        imgsz=640,
        batch=8,
        name='butterfly_yolo',
        plots=True,
        device='cpu' # Change to '0' if you have NVIDIA GPU
    )
    print("✓ Training complete!")

    # --- STEP 3: COPY MODEL TO ROOT ---
    source = "runs/detect/butterfly_yolo/weights/best.pt"
    destination = "best_model.pt"
    
    if os.path.exists(source):
        shutil.copy(source, destination)
        print(f"✓ Best model copied to: {destination}")
    else:
        print(f"❌ Could not find model at {source}")
# 2. Define the path to your data.yaml
# This must match the location in your file explorer
data_yaml = 'dataset/data.yaml'

# 3. Train the model
if os.path.exists(data_yaml):
    print("Starting training...")
    results = model.train(
        data=data_yaml,
        epochs=100,
        imgsz=640,
        batch=16,
        name='butterfly_yolo',  # Results will be saved in 'runs/detect/butterfly_yolo'
        plots=True
    )
    print("Training finished!")
else:
    print(f"Error: {data_yaml} not found. Please create the dataset folder and data.yaml file.")