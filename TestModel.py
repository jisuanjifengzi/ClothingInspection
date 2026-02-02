import cv2
from ultralytics import YOLO

# 加载模型
model = YOLO(r"E:\CodeBase_YangJunJie\ClothingInspection\runs\detect\Final_Model_V6\weights\best.pt")
image_path = r"E:\CodeBase_YangJunJie\ClothingInspection\Fabric Hole Detection Project.v1i.yolov11\train\images\240_F_145470750_xzAxT3pNBC4D7GiiebRd3a2KcfDdZ2zN_jpg.rf.f38fd91ebcdee0490a65383d50bb0e02.jpg"

# 推理
results = model.predict(source=image_path, conf=0.5)
result = results[0]

# 【核心步骤】让 YOLO 帮你把框画在图上，生成一张新图
annotated_frame = result.plot()

# 使用 OpenCV 弹窗显示这张新图
cv2.imshow("YOLO Detection Result", annotated_frame)

# 【关键】0 表示无限等待，直到你按键盘上的任意键
print("图片已显示，按键盘任意键关闭窗口...")
cv2.waitKey(0)

# 关闭所有窗口
cv2.destroyAllWindows()