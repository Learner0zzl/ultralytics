from ZLutils import *


if __name__ == '__main__':
    # 16bit转为8bit
    raw_dir = r"E:\Data\Food\1202_raw_u8\raw"
    imgs = find_files_by_ext(raw_dir, ".png", mode="path")
    for img_path in imgs:
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        img_8u = (img / 256.0).astype(np.uint8)
        cv2.imwrite(img_path, img_8u)
    # 划分训练集和验证集
    raw_dir = r"E:\Data\Food\1202_raw_u8\raw"
    dst_dir = r"E:\Data\Food\1202_raw_u8"
    split_img_and_label_by_each_classes(raw_dir, raw_dir, dst_dir, img_formats=".png", val_ratio=0.2, batch_size=4, check=False)
    # NG标注标签和OK数据空白标签用X-Anylabeling生成
