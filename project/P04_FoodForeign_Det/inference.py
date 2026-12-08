import cv2
import numpy as np
import os
import os.path as osp
from ultralytics import YOLO
from ZLutils import find_files_by_ext, cv2_imread, cv2_imwrite, Timer, draw_labelme_annotation


def postprocess(result):
    cls = "OK"
    conf = 0.0
    result = result.summary()
    if len(result):
        result.sort(key=lambda x: x["confidence"], reverse=True)
        cls = result[0]["name"]
        conf = result[0]["confidence"]

    return cls, conf


def postprocess2(result, show_img):
    cls = "OK"
    conf = 0.0
    result = result.summary()
    if len(result):
        result.sort(key=lambda x: x["confidence"], reverse=True)
        cls = result[0]["name"]
        conf = result[0]["confidence"]
        for res in result:
            x1, x2, y1, y2 = res['box']['x1'], res['box']['x2'], res['box']['y1'], res['box']['y2']
            conf_r = res['confidence']
            name = res['name']
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            r = int((x2 - x1) / 2)
            if r < 10:
                r = 10
            else:
                r = ((r // 5) + 1) * 5
            cv2.circle(show_img, (cx, cy), r, (0, 0, 255), 1)
            cv2.putText(show_img, f"{name}: {conf_r:.2f}", (cx, cy - 10 - r), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return cls, conf, show_img


def clip_stretch_8u3ch(src: np.ndarray, thr_u8: int) -> np.ndarray:
    """
    截断式对比度拉伸，适配8位3通道uint8图像
    复刻原clip_stretch算法思想：[0,thr_u8]线性拉伸到0‑255，大于thr_u8饱和为255
    :param src: 输入图像 (H,W,3), dtype=np.uint8
    :param thr_u8: 截断阈值，取值范围 [1,255]，不能为0（避免除零）
    :return: 拉伸后图像 (H,W,3), dtype=np.uint8
    """
    assert src.dtype == np.uint8, "输入必须为uint8图像"
    assert len(src.shape) == 3 and src.shape[-1] == 3, "输入必须是3通道图像 HxWx3"
    assert 1 <= thr_u8 <= 255, "thr_u8 取值范围1~255"

    # 转浮点运算，防止uint8溢出
    f = src.astype(np.float32)
    thr = float(thr_u8)

    # 大于阈值的掩码
    mask = f > thr

    # [0, thr_u8] 线性拉伸映射到 [0,255]
    res = f * (255.0 / thr)
    # 超过阈值部分饱和截断到最大值255
    res[mask] = 255.0

    # 边界保护，再转回uint8
    res = np.clip(res, 0, 255)
    dst = res.astype(np.uint8)
    return dst


if __name__ == '__main__':
    project_dir = r"E:\Git\ultralytics\runs\detect\P04_FoodForeign_Det"
    model_name = r"1113_e150_i1024_b8_d180_raw_u8_1cls"
    model = YOLO(rf"{project_dir}\{model_name}\weights\best.pt")
    parameters = {
        "conf": 0.3,
        "save_txt": False,
        # "show_labels": False,
    }
    data_set = r"1113_raw_u8"
    # sub = "train"
    # for sub in ["train", "val"]:
    for sub in ["test"]:
        # root_dir = rf"E:\Data\Food\{data_set}\images\{sub}"
        root_dir = rf"E:\Data\Food\1113_raw_u8\test"
        img_paths = find_files_by_ext(root_dir, '.png', mode="dict", func=lambda f: osp.splitext(f)[0])
        # json_dir = rf"E:\Data\Food\{data_set}\jsons\{sub}"
        json_dir = rf"E:\Data\Food\1113_raw_u8\test"
        json_paths = find_files_by_ext(json_dir, '.json', mode="dict", func=lambda f: osp.splitext(f)[0])
        dst_dir = rf"{project_dir}\{model_name}\C5_conf{parameters['conf']}_{sub}"
        os.makedirs(dst_dir, exist_ok=True)
        # 是否在原图上画标注进行对比
        show_label = True
        # pred计数
        pred_count = 0
        timer = Timer()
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
            pred_count += len(result)
            # cls, conf = postprocess(result)
            # result.show()  # display to screen
            # result.save(filename=rf"{img_path}_show.png")  # save to disk
            # show_img = result.plot()
            cls, conf, show_img = postprocess2(result, src_img.copy())
            img_name = osp.basename(img_path)
            old_cls = osp.basename(osp.dirname(img_path))
            dst_path = osp.join(dst_dir, cls, img_name + f"#conf_{conf}#label_{old_cls}.png")
            os.makedirs(osp.dirname(dst_path), exist_ok=True)
            if show_label:
                timer.tic(stage="draw_label")
                json_path = json_paths.get(name, None)
                print(f"json_path={json_path}")
                if json_path:
                    label_img = draw_labelme_annotation(src_img, json_path)
                else:
                    label_img = src_img.copy()
                    label_img = clip_stretch_8u3ch(label_img, 150)
                timer.hold()
                show_img = np.hstack((label_img, show_img))
            cv2_imwrite(dst_path, show_img, ".png")
            # if idx == 10:
            #     break
    print(timer.print_stats())
    print(f"pred_count={pred_count}")
