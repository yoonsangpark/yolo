import os
import torch
from ultralytics import YOLO

def train():
    model = YOLO("yolo11n.pt")

    dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(dir, 'Football-Player-Dataset', 'data.yaml')

    train_results = model.train(
        data=data_path,
        epochs=5,
        batch=4,  # reduce batch size to lower memory pressure
        workers=0,  # disable dataloader multiprocessing on Windows
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    print(train_results)

def inference():
    model = YOLO("best.pt")
    results = model.predict("test.jpg", imgsz=640)
    results[0].show()


if __name__ == "__main__":
    inference()