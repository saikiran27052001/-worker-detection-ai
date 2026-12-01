from ultralytics import YOLO
from config import DEVICE

if __name__ == "__main__":

    model = YOLO(
        "runs/detect/runs/pothole/third_training/weights/best.pt"
    )

    metrics = model.val(
        data="datasets/potholes/ready_v3/data.yaml",
        split="test",
        device=DEVICE,
        workers=0,
        batch=8,
        plots=True,
        project="runs/pothole",
        name="evaluation_v3"
    )

    print("\n--- V3 TEST RESULTS ---")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall: {metrics.box.mr:.3f}")
    print(f"mAP@50: {metrics.box.map50:.3f}")
    print(f"mAP@50-95: {metrics.box.map:.3f}")
