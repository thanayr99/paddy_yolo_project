from ultralytics import YOLO
import os
import glob

def get_latest_best_weight():
    """
    Finds the latest best.pt file from runs/classify/train
    """
    weight_paths = glob.glob("runs/classify/train*/weights/best.pt")
    if not weight_paths:
        raise FileNotFoundError("❌ No best.pt file found in runs/classify/")
    # Pick the latest modified one
    latest = max(weight_paths, key=os.path.getmtime)
    return latest

def predict(image_path="sample.jpg"):
    """
    Run prediction on a single image
    """
    weights = get_latest_best_weight()
    print(f"✅ Using weights: {weights}")

    model = YOLO(weights)
    results = model(image_path)

    for r in results:
        probs = r.probs
        pred_class = model.names[probs.top1]
        confidence = probs.top1conf.item()
        print(f"Predicted class: {pred_class}, Confidence: {confidence:.4f}")

if __name__ == "__main__":
    predict("sample.jpg")  # 🔹 Change to your test image
