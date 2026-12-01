from ultralytics import YOLO
from config import DEVICE

if __name__ == "__main__":

    model = YOLO(
        "runs/detect/runs/pothole/third_training/weights/best.pt"
    )

    for result in model.predict(
        source="Dashcam-front.mp4",
        device=DEVICE,
        conf=0.20,
        save=True,
        stream=True,
        project="runs/pothole",
        name="video_test_v3"
    ):
        pass

    print("V3 video analysis completed!")
