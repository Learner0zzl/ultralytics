import cv2
import numpy as np
import os
import os.path as osp
from ultralytics import YOLO
from my_utils import *


def postprocess(result):
    cls = "OK"
    conf = 0.0
    result = result.summary()
    if len(result):
        result.sort(key=lambda x: x["confidence"], reverse=True)
        cls = result[0]["name"]
        conf = result[0]["confidence"]

    return cls, conf


if __name__ == '__main__':
    project_dir = r"E:\Git\ultralytics\runs\segment\P03_Plastics_Seg"
    model_name = r"0910_e100_i640_b8_v2_crop_cfg2_yolo26n"
    model = YOLO(rf"{project_dir}\{model_name}\weights\best.pt")
    parameters = {
        "conf": 0.25,
        "save_txt": False,
        "show_labels": False,
        "show_boxes": False,
        "show_conf": False,
    }
    # data_set = r"0903_raw_u8"
    rois = [
        [0, 0, 640, 640],
        [0, 640, 640, 640],
        [640, 0, 640, 640],
        [640, 640, 640, 640],
        [1280, 0, 640, 640],
        [1280, 640, 640, 640]
    ]
    # sub = "train"
    # for sub in ["train", "val"]:
    for sub in ["raw_crop"]:
        # root_dir = rf"E:\Data\Food\{data_set}\images\{sub}"
        root_dir = rf"E:\Data\Plastic\SegData\0903\raw_crop"
        img_paths = find_files_by_ext(root_dir, '.bmp', mode="dict", func=lambda f: osp.splitext(f)[0])
        # json_dir = rf"E:\Data\Food\{data_set}\jsons\{sub}"
        json_dir = rf"E:\Data\Plastic\SegData\0903\raw_crop"
        json_paths = find_files_by_ext(json_dir, '.json', mode="dict", func=lambda f: osp.splitext(f)[0])
        dst_dir = rf"{project_dir}\{model_name}\YOLO26_conf{parameters['conf']}_{sub}"
        os.makedirs(dst_dir, exist_ok=True)
        # 是否在原图上画标注进行对比
        show_label = False
        timer = Timer()
        for idx, (name, img_path) in enumerate(img_paths.items()):
            # if "PVC" not in name:
            #     continue
            # if name not in ["PVC", "xiaobai"]:
            #     continue
            print(f"{idx + 1}/{len(img_paths)}: \nimg_path={img_path}")
            src_img = cv2_imread(img_path, flags=cv2.IMREAD_COLOR)
            if src_img is None:
                continue
            shapes = []
            for idx, (x, y, w, h) in enumerate(rois):
                crop_img = src_img[y: y + h, x: x + w]
                timer.tic(stage="inference")
                result = model.predict(crop_img, **parameters)[0]
                timer.hold()
                # print(result)
                # cls, conf = postprocess(result)
                # result.show()  # display to screen
                # result.save(filename=rf"{img_path}_show.png")  # save to disk
                show_img = result.plot(labels=False, boxes=False)
                img_name = osp.basename(img_path)
                # old_cls = osp.basename(osp.dirname(img_path))
                # dst_path = img_path.replace(root_dir, dst_dir)
                # dst_path = osp.join(dst_dir, cls, img_name + f"#conf_{conf}#label_{old_cls}.png")
                dst_path = osp.join(dst_dir, f"{img_name}_{idx}_c.jpg")
                os.makedirs(osp.dirname(dst_path), exist_ok=True)
                if show_label:
                    timer.tic(stage="draw_label")
                    json_path = json_paths.get(name, None)
                    print(f"json_path={json_path}")
                    if json_path:
                        label_img = draw_labelme_annotation(src_img, json_path)
                    else:
                        label_img = src_img.copy()
                    timer.hold()
                    show_img = np.hstack((label_img, show_img))
                cv2_imwrite(dst_path, show_img)
                # 保存标注
                # yolo_seg2x_anylabeling(result.summary(), dst_path, w, h,
                #                        new_json_path=dst_path.replace(".jpg", ".json"))
                json_data = yolo_seg2x_anylabeling(result.summary(), dst_path, 1920, 1280, dx=x, dy=y)
                shapes.extend(json_data["shapes"])
                # if idx == 10:
                #     break
            # 合并大图标注
            # new_json_data = create_x_anylabeling_json(shapes, 1920, 1280, Path(img_path).name)
            # new_json_path = Path(root_dir) / f"{name}.json"
            # with open(new_json_path, 'w', encoding='utf-8') as f:
            #     json.dump(new_json_data, f, ensure_ascii=False, indent=2)
    print(timer.print_stats())
