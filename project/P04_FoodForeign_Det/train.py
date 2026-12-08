# -*- coding: utf-8 -*-
from ultralytics import YOLO


def train():
    # Load a model
    model = YOLO("yolo11n.yaml").load(r"E:\Git\ultralytics\weights\yolo11n.pt")  # build from YAML and transfer weights
    print(model.info(verbose=True))
    # Train the model
    results = model.train(data=r"project\P04_FoodForeign_Det\dataset.yaml",
                          cfg=r"project\P04_FoodForeign_Det\cfg.yaml",
                          epochs=100, imgsz=1024, batch=8, close_mosaic=10, save=True,
                          project=r"E:\Git\ultralytics\runs\detect\P04_FoodForeign_Det",
                          name=r"1202_e100_i1024_b8_d180_raw_u8_1cls")
                          # name=r"only_test")

if __name__ == '__main__':
    train()
