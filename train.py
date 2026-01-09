from ultralytics import YOLO
import os

# Paths
DATA_DIR = os.path.join("data", "paddy_classify")

def train(backbone="yolov8n-cls.pt", epochs=50, imgsz=224, batch=16):
    """
    Train YOLO for classification on paddy dataset
    """
    model = YOLO(backbone)  # classification backbone

    model.train(
        data=DATA_DIR,        # classification dataset folder
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs/classify",  # ✅ save here
        name="train"              # ✅ ensures runs/classify/train/
    )

    print("✅ Training completed! Model saved at runs/classify/train/weights/best.pt")

if __name__ == "__main__":
    # Example: small model training
    train(backbone="yolov8n-cls.pt", epochs=50)
