from my_utils import *


if __name__ == '__main__':
    # 裁减标注
    # src = r"E:\Data\Plastic\SegData\0903\raw_crop_v2"
    # dst = r"E:\Data\Plastic\SegData\0903\raw_crop_v2_crop"
    # rois = [
    #     [0, 0, 640, 640],
    #     [0, 640, 640, 640],
    #     [640, 0, 640, 640],
    #     [640, 640, 640, 640],
    #     [1280, 0, 640, 640],
    #     [1280, 640, 640, 640]
    # ]
    # crop_img_and_label(src, dst, rois, True, img_format='.bmp', filter_area=25, simplify_points=True)

    # 划分训练-验证集
    # src = r"E:\Data\Plastic\SegData\0903\raw_crop_v2_crop"
    # dst = r"E:\Data\Plastic\SegData\0903"
    # split_img_and_label(src, src, dst, img_formats='.jpg', label_formats='.json', val_ratio=0.2, batch_size=4)

    # X-Anylabeling 转 YOLO-Seg
    json_dir = r"E:\Data\Plastic\SegData\0903\jsons"
    names = ['ABS_透明', 'ABS_乳白', 'ABS_黑色', 'ABS_红', 'ABS_绿', 'ABS_蓝', 'ABS_黄', 'ABS_花',
             'PE_透明', 'PE_乳白', 'PE_黑色', 'PE_红', 'PE_绿', 'PE_蓝', 'PE_黄', 'PE_花',
             'PP_透明', 'PP_乳白', 'PP_黑色', 'PP_红', 'PP_绿', 'PP_蓝', 'PP_黄', 'PP_花',
             'PS_透明', 'PS_乳白', 'PS_黑色', 'PS_红', 'PS_绿', 'PS_蓝', 'PS_黄', 'PS_花',
             'PVC_透明', 'PVC_乳白', 'PVC_黑色', 'PVC_红', 'PVC_绿', 'PVC_蓝', 'PVC_黄', 'PVC_花',
             '杂物']
    x_anylabeling2yolo_seg(json_dir, names, None, True)

    print("Done")
