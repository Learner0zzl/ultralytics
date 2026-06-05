from ultralytics import YOLO


if __name__ == '__main__':
    # model = YOLO("yolo11n-cls.yaml").load(r"E:\Git\ultralytics\weights\yolo11n-cls.pt")
    # model = YOLO("yolo11n-cls.yaml").load(r"E:\Git\ultralytics\runs\classify\test\test_06039\weights\last.pt")
    # model = YOLO(r"E:\Git\ultralytics\runs\classify\test\test_0603\weights\last.pt")
    #
    # # Train the model
    # results = model.train(data=rf"E:\Data\TrainSet\56_NRLY_LiASO_cls\0602_a1.3b15\images",
    #                       epochs=100, imgsz=320, batch=16, resume=True,
    #                       name=rf"test\test_0603")

    # 训练指令
    # yolo train model=yolo11n-cls.yaml pretrained=yolo11n-cls.pt data=E:\Data\TrainSet\56_NRLY_LiASO_cls\0602_a8b12\images epochs=2 imgsz=160 batch=8 project=E:\Git\ultralytics\runs\classify name=test\test_0603
    # 训练中断恢复指令
    # yolo train model=yolo11n-cls.yaml resume=E:\Git\ultralytics\runs\classify\test\test_0603\weights\last.pt data=E:\Data\TrainSet\56_NRLY_LiASO_cls\0602_a1.3b15\images epochs=100 imgsz=320 batch=16 project=E:\Git\ultralytics\runs\classify name=test\test_0603
    # 服务器上训练测试指令 分类
    # yolo train model=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/03-SXSJ/2026-05-28/SXSJ_20260603_163000/C5_SXSJ_260603_S_01_C-M.yaml pretrained=yolo11n-cls.pt data=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/03-SXSJ/2026-05-28/SXSJ_20260603_163000 epochs=10 imgsz=160 batch=8 project=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/03-SXSJ/2026-05-28/SXSJ_20260603_163000 name=C5_SXSJ_260603_S_01_C
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/03-SXSJ/2026-05-28/SXSJ_20260603_163000/C5_SXSJ_260603_S_01_C-M.yaml pretrained=yolo11n-cls.pt data=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/03-SXSJ/2026-05-28/SXSJ_20260603_163000 epochs=20 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/03-SXSJ/2026-05-28/SXSJ_20260603_163000 name=C5_SXSJ_260605_S_01_C'
    # 服务器上训练测试指令 识别
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/04-FYGSK/2026-06-05/FYGSK_20260605_133400/C5_FYGSK_D-M.yaml pretrained=yolo11n.pt data=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/04-FYGSK/2026-06-05/FYGSK_20260605_133400/C5_FYGSK_D-D.yaml epochs=20 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/04-FYGSK/2026-06-05/FYGSK_20260605_133400 name=C5_FYGSK_260605_S_01_D'

    # PyTorch
    # import torch
    # from torchvision import models
    #
    # net = models.efficientnet_b0(pretrained=False)
    # torch.onnx.export(net, torch.randn(1, 3, 224, 224), "effb0.onnx")
    pass
