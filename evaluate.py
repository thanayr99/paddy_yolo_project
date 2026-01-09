from ultralytics import YOLO

def evaluate():
    # Correct path to your best weights
    weights = "data/paddy_classify/runs/classify_yolov8n-cls/weights/best.pt"
    data = "data/paddy_classify"  # dataset folder

    # Load model
    model = YOLO(weights)

    # Evaluate the model on validation set
    metrics = model.val(data=data, split="val")

    print("✅ Evaluation completed!")
    print(metrics)

if __name__ == "__main__":
    evaluate()
