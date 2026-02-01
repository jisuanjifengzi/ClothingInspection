import cv2
from ultralytics import YOLO

# 加载模型
model = YOLO(r"E:\CodeBase_YangJunJie\ClothingInspection\runs\detect\Final_Model_V5\weights\best.pt")
image_path = r"E:\CodeBase_YangJunJie\ClothingInspection\Final_Merged_Dataset_v3\images\val\085116_jpg.rf.905667a3bab9245eb38766ab01e15d09.jpg"

# 推理
results = model.predict(source=image_path, conf=0.25)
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