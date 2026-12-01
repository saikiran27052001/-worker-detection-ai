from config import DEVICE
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=DEVICE,
    save=True
)

print("GPU test completed!")
