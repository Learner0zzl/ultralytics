import cv2
from ultralytics import YOLO

# 加载导出的 ONNX 模型
project_dir = r"E:\Git\ultralytics\runs\detect\P04_FoodForeign_Det"
model_name = r"1113_e150_i1024_b8_d180_raw_u8_1cls"
model = YOLO(rf"{project_dir}\{model_name}\weights\best_bs1.onnx")

# 运行推理
img_path = r"E:\Models\model_encrypt\bw.png"
results = model(img_path)
result = results[0]
show_img = result.plot()
show_path = r"E:\Models\model_encrypt\bw_onnx_show.jpg"
cv2.imwrite(show_path, show_img)
