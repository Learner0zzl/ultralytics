from ZLutils import split_img_for_yolo_classify


if __name__ == '__main__':
    src_dir = rf"E:\Data\Plastic\ColorCls\1103\raw"
    dst_dir = rf"E:\Data\Plastic\ColorCls\1103"
    split_img_for_yolo_classify(src_dir, dst_dir, val_ratio=0.2, test_ratio=0.2, batch_size=8, mode="copy")
