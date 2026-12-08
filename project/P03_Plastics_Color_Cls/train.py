# -*- coding: utf-8 -*-
from ultralytics import YOLO


def train():
    # Load a model
    model = YOLO("yolo11n-cls.yaml").load(r"E:\Git\ultralytics\weights\yolo11n-cls.pt")  # build from YAML and transfer weights
    # model = YOLO(r"E:\Git\ultralytics\runs\classify\09_GN_coal_cls\1024_e150_i320_b16\weights\best.pt")  # build from YAML and transfer weights

    # Train the model
    results = model.train(data=rf"E:\Data\Plastic\ColorCls\1103\images",
                          cfg=rf"project\P03_Plastics_Color_Cls\cfg.yaml",
                          epochs=200, imgsz=320, batch=16, close_mosaic=20, patience=0,
                          name=rf"P03_Plastics_Color_Cls\1103_e200_i320_b16")


if __name__ == '__main__':
    train()
