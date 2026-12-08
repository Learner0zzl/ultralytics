from ultralytics import YOLO

# Load the YOLO11 model
model_path = r"E:\Git\ultralytics\runs\detect\P04_FoodForeign_Det\1202_e100_i1024_b8_d180_raw_u8_1cls\weights\best.pt"
# model_path = r"E:\Git\ultralytics\runs\detect\P04_FoodForeign_Det\only_test\weights\best.pt"
model = YOLO(model_path)
model.export(format="onnx", batch=4)

# 输入固定为images   输出固定为output  下面方法已通过推理验证
# import onnx
# onnx_model_path = model_path.replace('.pt', '.onnx')
# model = onnx.load(onnx_model_path)
# model.graph.input[0].name = "images"
# model.graph.output[0].name = "output"
# model.graph.node[-1].output[0] = "output"
# onnx.checker.check_model(model, full_check=True)
# onnx.save(model, onnx_model_path.replace('.onnx', '_renamed.onnx'))

# 临时测试加解密 该方式可清除onnx文件中的标志性信息
# from ultralytics import YOLO
# import onnx
# from onnxslim import slim
#
# # Load the YOLO11 model
# model_path = r"E:\Models\best.pt"
# model = YOLO(model_path)
# out = model.export(format="onnx", batch=4, simplify=True)
# # 导出后再清除metadata
# onnx_model = onnx.load(out)
# onnx_model.metadata_props.clear()
# onnx_model.doc_string = ""
# onnx.save(onnx_model, out)