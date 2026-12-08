import os
import shutil
import cv2
from pathlib import Path
from ZLutils import find_files_by_ext

# from ultralytics import YOLO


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
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/05-AGTYK/2026-06-09/AGTYK_Test_0609_C_20260609_084140-C/C5_Color_260609_S_30_01_C-M.yaml pretrained=yolo11n-cls.pt data=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/05-AGTYK/2026-06-09/AGTYK_Test_0609_C_20260609_084140-C epochs=30 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/05-AGTYK/2026-06-09/AGTYK_Test_0609_C_20260609_084140-C name=C5_Color_260609_S_30_01_C'
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/02-RecognitionAlgorithm/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-09/AGTYK_Test_0609_C_20260609_084140-C/C5_Color_260609_S_30_01_C-M.yaml pretrained=yolo11n-cls.pt data=/home/02-RecognitionAlgorithm/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-09/AGTYK_Test_0609_C_20260609_084140-C epochs=30 imgsz=160 batch=16 project=/home/02-RecognitionAlgorithm/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-09/AGTYK_Test_0609_C_20260609_084140-C name=C5_Color_260609_S_30_02_C'
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-10/AGTYK_Test_0610_C_20260610_102551-C/C5_Color_260610_S_100_03_C-M.yaml resume=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-10/AGTYK_Test_0610_C_20260610_102551-C/C5_Color_260610_S_100_03_C/weights/last.pt data=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-10/AGTYK_Test_0610_C_20260610_102551-C epochs=100 imgsz=160 batch=8 project=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/00_TEST/2026-06-10/AGTYK_Test_0610_C_20260610_102551-C name=CC5_Color_260610_S_100_03_C'
    # 服务器上训练测试指令 识别
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/04-FYGSK/2026-06-05/FYGSK_20260605_133400/C5_FYGSK_D-M.yaml pretrained=yolo11n.pt data=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/04-FYGSK/2026-06-05/FYGSK_20260605_133400/C5_FYGSK_D-D.yaml epochs=20 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/test08/02-Color/02-XC/04-FYGSK/2026-06-05/FYGSK_20260605_133400 name=C5_FYGSK_260605_S_01_D'
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_100_02_C-M.yaml pretrained=yolo11n-cls.pt data=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_100_02_C-D.yaml epochs=100 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D name=C5_FYGSK_260610_S_100_00_C'
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_100_02_C-M.yaml resume=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_100_00_C/weights/last.pt data=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_100_02_C-D.yaml epochs=100 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D name=C5_FYGSK_260610_S_100_00_C'
    # bash -c 'umask 0002 && /home/honesortai/miniforge3/bin/mamba run -n yolo yolo train model=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_50_03_C-M.yaml resume=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_50_03_C/weights/last.pt data=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D/C5_FYGSK_260610_S_50_03_C-D.yaml epochs=50 imgsz=160 batch=16 project=/home/honesortai/HonesortAI/files/ZhangZiliang/02-Color/01-SY/23-FYGSK/2026-06-10/FYGSK_Test_0610_D_20260610_103209-D name=C5_FYGSK_260610_S_50_03_C'


    # PyTorch
    # import torch
    # from torchvision import models
    #
    # net = models.efficientnet_b0(pretrained=False)
    # torch.onnx.export(net, torch.randn(1, 3, 224, 224), "effb0.onnx")

    # img = cv2.imread(r"E:\Data\aluminum\1\cal_1400_128\10.png")
    # roi = img[2:40, 570:619]
    # # roi = img[20:48, 669:708]
    # cv2.imwrite(r"E:\Data\aluminum\1\1400_10_1.png", roi)

    # tmp
    # color_map = {
    #     '0': "乳白",
    #     '1': "大白",
    #     '2': "小白",
    #     '3': "杂物",
    #     '4': "红",
    #     '5': "绿",
    #     '6': "花",
    #     '7': "蓝",
    #     '8': "透明",
    #     '9': "黄",
    #     '10': "黑色"
    # }
    # color_map = {
    #     '0': "乳白",
    #     '1': "大白",
    #     '2': "红",
    #     '3': "绿",
    #     '4': "花",
    #     '5': "蓝",
    #     '6': "透明",
    #     '7': "黄",
    #     '8': "黑色"
    # }
    # import os
    # root_dir = r"E:\Data\Plastic\ColorCls\1103\images\train"
    # for _dir in os.listdir(root_dir):
    #     src = os.path.join(root_dir, _dir)
    #     dst = os.path.join(root_dir, color_map[_dir])
    #     os.rename(src, dst)
    #

    # 对齐数据集
    # src_dirs = r"E:\Data\Plastic\ColorCls\1102\raw"
    # target_dirs = [
    #     r"E:\Data\Plastic\SegData\0903\raw_crop\color_classify_result_cfg0903_v2.3",
    #     r"E:\Data\Plastic\SegData\0910\raw_crop\color_classify_result_cfg0903_v2.3",
    #     r"E:\Data\Plastic\SegData\0917\raw_crop\color_classify_result_cfg0903_v2.3"
    # ]
    # dst_dir = r"E:\Data\Plastic\ColorCls\1102\raw\模糊"
    # os.makedirs(dst_dir, exist_ok=True)
    # img_paths = find_files_by_ext(src_dirs, ".png", mode="dict")
    # tar_paths = dict()
    # for target_dir in target_dirs:
    #     paths = find_files_by_ext(target_dir, ".png", mode="dict")
    #     tar_paths.update(paths)
    # num0, num1, num2, num3 = 0, 0, 0, 0
    # names = img_paths.keys() | tar_paths.keys()
    # for name in names:
    #     if name in img_paths and name in tar_paths:
    #         num0 += 1
    #     elif name in img_paths:
    #         num1 += 1
    #     elif name in tar_paths:
    #         num2 += 1
    #         shutil.copy2(tar_paths[name], dst_dir)
    #     else:
    #         num3 += 1
    #
    # print(f"数据集中共{len(img_paths)}个样本，有{num0}个样本在目标文件夹中")
    # print(f"其余有{num1}个样本在源文件夹中，{num2}个样本在目标文件夹中，{num3}个样本在两个文件夹中都没有")

    # src_dir1 = r"E:\Data\Plastic\ColorCls\1102\raw"
    # src_dir2 = r"E:\Data\Plastic\ColorCls\1103\raw"
    # src_dir1 = r"E:\Data\Plastic\ColorCls\1102\images\val"
    # src_dir2 = r"E:\Data\Plastic\ColorCls\1103\images\val"
    # img_paths1 = find_files_by_ext(src_dir1, ".png", mode="dict")
    # img_paths2 = find_files_by_ext(src_dir2, ".png", mode="dict")
    # num = 0
    # for name in img_paths2.keys():
    #     if name in img_paths1:
    #         cls1 = Path(img_paths1[name]).parent.name
    #         cls2 = Path(img_paths2[name]).parent.name
    #         if cls1 != cls2:
    #             print(name, cls1, cls2)
    #             # shutil.move(img_paths2[name], os.path.join(src_dir2, cls1))
    #     else:
    #         print(name, "不在src1中")
    #         # shutil.move(img_paths2[name], src_dir2)

        # try:
        #     if name in img_paths1:
        #         shutil.move(img_paths2[name], r"E:\Data\Plastic\ColorCls\1103\模糊")
        # except:
        #     pass

    pass
