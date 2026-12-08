import cv2
import numpy as np
import os
import os.path as osp
from ultralytics import YOLO
from ZLutils import find_files_by_ext, cv2_imread, cv2_imwrite, Timer, plot_confusion_matrix, batch_evaluate_all_classes


if __name__ == '__main__':
    project_dir = r"E:\Git\ultralytics\runs\classify\P03_Plastics_Color_Cls"
    model_name = r"1103_e200_i320_b16"
    model = YOLO(rf"{project_dir}\{model_name}\weights\best.pt")

    name2idx = {}
    idx2name = {}
    for idx, name in model.names.items():
        name2idx[name] = idx
        idx2name[idx] = name

    names = []
    for i in range(len(model.names)):
        names.append(model.names[i])

    parameters = {
        "conf": 0.3,
        "save_txt": False,
        # "show_labels": False,
    }
    data_set = r"1103"
    # sub = "train"
    for sub in ["val", "test"]:
    # for sub in ["raw"]:
        root_dir = rf"E:\Data\Plastic\ColorCls\{data_set}\images\{sub}"
        # root_dir = rf"E:\Data\Plastic\ColorCls\1103\模糊"
        img_paths = find_files_by_ext(root_dir, '.png', mode="dict", func=lambda f: osp.splitext(f)[0])
        dst_dir = rf"{project_dir}\{model_name}\C5_conf{parameters['conf']:.2f}_{data_set}_{sub}"
        os.makedirs(dst_dir, exist_ok=True)
        timer = Timer()
        true = []
        pred = []
        score = []
        for idx, (name, img_path) in enumerate(img_paths.items()):
            # if "3-0.99316_C_1_20250616_171704_23" not in name:
            #     continue
            print(f"{idx+1}/{len(img_paths)}: \nimg_path={img_path}")
            src_img = cv2_imread(img_path, flags=cv2.IMREAD_COLOR)
            if src_img is None:
                continue
            if idx < 5:
                result = model.predict(src_img, **parameters)[0]
            else:
                timer.tic(stage="inference")
                result = model.predict(src_img, **parameters)[0]
                timer.hold()
            # print(result)
            top1 = result.probs.top1  # top predicted class ID
            top1_conf = result.probs.top1conf  # top prediction confidence
            top1_name = result.names[top1]
            label = f"{top1_name}: {top1_conf:.2f}"
            img_name = osp.basename(img_path)
            old_cls = osp.basename(osp.dirname(img_path))
            dst_path = osp.join(dst_dir, top1_name, img_name + f"#pred_{top1_name}#conf_{top1_conf:.3f}#label_{old_cls}.png")
            os.makedirs(osp.dirname(dst_path), exist_ok=True)

            cv2_imwrite(dst_path, src_img, ".png")

            pred.append(top1)
            true.append(name2idx[old_cls])
            score.append(result.probs.data.cpu().numpy())
            # if idx == 10:
            #     break

        show_name = osp.basename(dst_dir)
        # 混淆矩阵
        save_path = osp.join(dst_dir, show_name + f"_confusion_matrix_{sub}.png")
        cm, report = plot_confusion_matrix(true, pred, names, save_path)

        # 纯度-带出率曲线
        # save_path = osp.join(dst_dir, show_name + f"_purity_carryover_curve_{sub}.png")
        summary_df, curve_data = batch_evaluate_all_classes(
            y_true=np.array(true),
            score_matrix=np.array(score),
            class_names=idx2name,
            out_dir=dst_dir,
            top_k=3
        )
        print("\n===== 全局纯度Top3汇总 =====")
        print(summary_df)

    print(timer.print_stats())
