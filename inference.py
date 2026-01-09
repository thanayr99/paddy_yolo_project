import os
import csv
from ultralytics import YOLO

# Path to your trained weights
weights = r"data\paddy_classify\runs\classify_yolov8n-cls\weights\best.pt"

# Folder with test images
image_folder = "test_images"  # <-- put your test images here

# Output CSV file
output_csv = "inference_results.csv"

def run_inference():
    model = YOLO(weights)

    # Collect all image files in the folder
    image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not image_files:
        print("❌ No images found in folder:", image_folder)
        return

    results_list = []

    for img in image_files:
        img_path = os.path.join(image_folder, img)
        results = model(img_path)

        for r in results:
            pred_class = r.names[r.probs.top1]  # class name
            confidence = float(r.probs.top1conf)  # confidence score

            print(f"Image: {img} | Predicted: {pred_class} | Confidence: {confidence:.4f}")

            results_list.append([img, pred_class, confidence])

    # Save to CSV
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Predicted_Class", "Confidence"])
        writer.writerows(results_list)

    print(f"\n✅ Inference complete! Results saved to {output_csv}")

if __name__ == "__main__":
    run_inference()
