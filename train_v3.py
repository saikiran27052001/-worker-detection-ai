from ultralytics import YOLO
from config import DEVICE

if __name__ == "__main__":

    model = YOLO("yolo26n.pt")

    model.train(
        data="datasets/potholes/ready_v3/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=DEVICE,
        workers=0,
        patience=20,
        save_period=10,
        project="runs/pothole",
        name="third_training"
    )

    print("Third training completed!")
