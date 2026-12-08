from ultralytics import YOLO


def train():
    # Load a model
    # model = YOLO("yolo11n-seg.yaml").load(r"E:\Git\ultralytics\weights\yolo11n-seg.pt")  # build from YAML and transfer weights
    model = YOLO("yolo26n-seg.yaml").load(r"E:\Git\ultralytics\weights\yolo26n-seg.pt")  # build from YAML and transfer weights
    # model = YOLO(r"E:\Git\ultralytics\runs\segment\ore_seg\0812_e100_i2048_b4\weights\best.pt")  # build from YAML and transfer weights

    # Train the model
    results = model.train(data=r"project\P03_Plastics_Seg\dataset.yaml",
                          cfg=r"project\P03_Plastics_Seg\cfg2.yaml",
                          epochs=100, imgsz=640, batch=8, workers=0,
                          name=r"P03_Plastics_Seg\0910_e100_i640_b8_v2_crop_cfg2_yolo26n")

if __name__ == '__main__':
    train()
