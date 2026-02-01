import json
import os
import cv2
import shutil

# ===================== 配置路径 =====================
# 1. 原始数据的根目录
ROOT_DIR = r"E:\CodeBase_YangJunJie\Datasets\Cloth\smartdiagnosisofclothflaw_round1train1_datasets\guangdong1_round1_train1_20190818"  # 修改为你解压后的根目录

# 2. 原始图片文件夹名 (根据README)
DEFECT_IMG_DIR = os.path.join(ROOT_DIR, "defect_Images")
NORMAL_IMG_DIR = os.path.join(ROOT_DIR, "normal_Images")

# 3. 原始标注文件路径
JSON_PATH = os.path.join(ROOT_DIR, "Annotations", "anno_train.json")

# 4. 你想要输出的 YOLO 格式数据集目录
OUTPUT_DIR = r"E:\CodeBase_YangJunJie\Datasets\ClothOut"
OUTPUT_IMAGES = os.path.join(OUTPUT_DIR, "images")
OUTPUT_LABELS = os.path.join(OUTPUT_DIR, "labels")

# ===================== 类别映射表 =====================
# 键：阿里数据集里的中文名 (Unicode解码后)
# 值：你的 YOLO 类别 ID (0: hole, 1: stain, 2: wrinkle)
# 不在这个表里的类别，脚本会自动忽略
TARGET_CLASSES = {
    "破洞": 0,

    "水渍": 1,
    "油渍": 1,
    "污渍": 1,
    "浆斑": 1,

    "死皱": 2,
    "稀密档": 2,
    "浪纹档": 2,
    "色差档": 2  # 这种有时候像褪色，也可以算作面料损伤
}


def convert_bbox(size, box):
    """ 将 [xmin, ymin, xmax, ymax] 转为 YOLO [xc, yc, w, h] """
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (x * dw, y * dh, w * dw, h * dh)


def main():
    # 1. 创建输出目录
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_LABELS, exist_ok=True)

    # 2. 加载 JSON
    print(f"正在加载标注文件: {JSON_PATH} ...")
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"原始标注共 {len(data)} 条，开始处理...")

    processed_files = set()  # 记录处理过的图片，防止重复复制
    count_keep = 0
    count_ignore = 0

    # 3. 处理有瑕疵的图片 (defect Images)
    for item in data:
        img_name = item['name']
        defect_name = item['defect_name']  # 已经是解码后的中文
        bbox = item['bbox']

        # 过滤类别
        if defect_name not in TARGET_CLASSES:
            count_ignore += 1
            continue

        new_id = TARGET_CLASSES[defect_name]

        # 图片源路径
        src_img_path = os.path.join(DEFECT_IMG_DIR, img_name)

        # 必须读图获取宽高
        if not os.path.exists(src_img_path):
            print(f"[警告] 图片缺失: {src_img_path}")
            continue

        # 为了效率，我们只读图片头信息，不解码像素
        # 如果你的 opencv 版本较老，可能需要完整读取
        img = cv2.imread(src_img_path)
        if img is None: continue
        h, w = img.shape[:2]

        # 转换坐标
        yolo_bbox = convert_bbox((w, h), bbox)

        # --- 写文件 ---
        # 1. 复制图片 (如果还没复制过)
        dst_img_path = os.path.join(OUTPUT_IMAGES, img_name)
        if img_name not in processed_files:
            shutil.copy2(src_img_path, dst_img_path)
            processed_files.add(img_name)

        # 2. 追加写入标签文件
        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(OUTPUT_LABELS, txt_name)

        with open(txt_path, 'a', encoding='utf-8') as f_out:
            f_out.write(f"{new_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n")

        count_keep += 1

    print(f"瑕疵图处理完毕。保留标注: {count_keep}, 忽略噪音: {count_ignore}")

    # 4. 处理无瑕疵图片 (normal Images)
    # 这一步是把背景图加进去，增强模型的抗干扰能力
    # 我们只取 20% 的 normal 图片，太多了会训练太慢
    print("正在处理 Normal 背景图...")
    normal_imgs = os.listdir(NORMAL_IMG_DIR)
    import random
    random.shuffle(normal_imgs)
    normal_subset = normal_imgs[:int(len(normal_imgs) * 0.2)]  # 取20%

    for img_name in normal_subset:
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')): continue

        src = os.path.join(NORMAL_IMG_DIR, img_name)
        dst = os.path.join(OUTPUT_IMAGES, img_name)

        # 复制图片
        shutil.copy2(src, dst)

        # 生成空的 TXT 文件 (表示这张图没毛病)
        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(OUTPUT_LABELS, txt_name)
        open(txt_path, 'w').close()

    print("全部转换完成！")
    print(f"最终数据集位置: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()