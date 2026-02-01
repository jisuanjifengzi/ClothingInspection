from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles  # 新增：用于提供静态文件访问
from pydantic import BaseModel
from ultralytics import YOLO
import requests
import numpy as np
import cv2
import uvicorn
import os
import uuid  # 用于生成唯一文件名
import json
import time # 记得导入 time 库
import qrcode
from PIL import Image
from io import BytesIO
import random
from concurrent.futures import ThreadPoolExecutor
import asyncio
import base64
import json
import os

DATA_FILE = "data.json"

# --- 1. 读取数据的函数 ---
def load_db():
    if not os.path.exists(DATA_FILE):
        return {} # 如果文件不存在，返回空
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

# --- 2. 保存数据的函数 ---
def save_db(data):
    with open(DATA_FILE, 'w', encoding='utf-8') as f:
        # ensure_ascii=False 保证中文能正常显示
        json.dump(data, f, indent=4, ensure_ascii=False)

app = FastAPI()
MOCK_DB = load_db()
# --- 配置部分 ---
MODEL_PATH = r'E:\CodeBase_YangJunJie\ClothingInspection\runs\detect\Final_Model_V4\weights\best.pt'
SAVE_DIR = "static"  # 图片保存的目录
# 注意：如果是本地测试，这里先写 localhost。如果是外网访问，这里要改成本地内网穿透的域名
BASE_URL = "https://31be5c18.r10.vip.cpolar.cn"

# [2] 阿里云 AIGC 配置
# ⚠️ 记得去阿里云重新生成一个Key
DASHSCOPE_API_KEY = "sk-ddf609475e3549f2ab75af0cff2b1a05"
AIGC_MODEL_NAME = "wanx2.1-t2i-turbo" # 推荐用 Turbo 版，速度快

# 确保保存目录存在
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# 关键：将 static 目录映射到 /static 路由，这样别人就能通过 http 访问里面的文件
app.mount("/static", StaticFiles(directory=SAVE_DIR), name="static")

print(f"正在加载模型: {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
print("模型加载完成！")


class ImageInput(BaseModel):
    image_url: str
# ================= 数据模型定义 =================

class ImageInput(BaseModel):
    image_url: str

class PromptInput(BaseModel):
    prompt: str

# --- 模拟的信用数据库 ---
MOCK_DB = {
    "user_001": {"score": 95, "level": "S", "tags": ["优质老客", "极速退款"]},
    "user_002": {"score": 85, "level": "B", "tags": ["普通用户"]},
    "user_003": {"score": 50, "level": "C", "tags": ["高频退货", "曾撕标"]},
    "李四": {"score": 92, "level": "S", "tags": ["高定玩家", "极速退款"]},  # 初始高分
}

class CreditInput(BaseModel):
    user_id: str

@app.post("/credit_query")
async def query_credit(input_data: CreditInput):
    uid = input_data.user_id
    # 查库，查不到就默认给个B级
    user_data = MOCK_DB.get(uid, {"score": 80, "level": "B", "tags": ["新用户"]})

    return {
        "status": "success",
        "user_id": uid,
        "data": user_data
    }

@app.post("/YOLODect")
async def detect(input_data: ImageInput):
    url = input_data.image_url.strip() # 去掉首尾空格
    print(f"[YOLO] 收到 URL: {url}")
    if not url.startswith("http"):
        return {
            "status": "error",
            "message": f"无效的图片链接: {url}。请提供 http 开头的链接。"
        }
    try:
        print(f"收到检测请求: {input_data.image_url}")

        # 1. 下载图片
        resp = requests.get(input_data.image_url, timeout=10)
        if resp.status_code != 200:
            return {"status": "error", "message": "无法下载图片"}

        image_array = np.asarray(bytearray(resp.content), dtype=np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img is None:
            return {"status": "error", "message": "图片解码失败"}

        # 2. 推理
        results = model.predict(source=img, conf=0.4)
        result = results[0]

        # 3. 解析结果 & 画图
        detections = []
        has_defect = False
        names = model.names
        annotated_img = result.plot()

        for box in result.boxes:
            has_defect = True
            cls_id = int(box.cls[0])
            cls_name = names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            detections.append({
                "type": cls_name,
                "confidence": round(conf, 2),
                "bbox": [int(i) for i in xyxy]
            })

        # 4. 【关键改动】保存图片到本地并生成 URL
        file_name = f"res_{uuid.uuid4()}.jpg"  # 生成唯一文件名
        file_path = os.path.join(SAVE_DIR, file_name)
        cv2.imwrite(file_path, annotated_img)  # 保存画好框的图

        # 这里的 URL 需要根据你实际的公网映射地址来修改
        # 如果你用了 cpolar，这里应该改成 cpolar 给你的那个 https://xxxx.cpolar.cn
        result_url = f"{BASE_URL}/static/{file_name}"

        response_data = {
            "status": "success",
            "has_defect": has_defect,
            "defect_count": len(detections),
            "details": detections,
            "result_image": result_url  # 现在返回的是链接，不是巨大的字符串了
        }

        print(f"检测完成，图片链接: {result_url}")
        return response_data

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


# ================= 接口 2: AIGC 防伪生成 (带自动轮询 + 二维码合成) =================

@app.post("/generate_texture")
async def generate_texture(input_data: PromptInput):
    print(f"[AIGC] 收到生成请求，提示词: {input_data.prompt}")

    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json",
        "X-DashScope-Async": "enable"
    }

    payload = {
        "model": AIGC_MODEL_NAME,
        "input": {
            "prompt": input_data.prompt + ", 极其复杂的工业防伪纹理, 纽索纹, 分形几何艺术, "
                                          "矢量线条, 钞票防伪底纹, 高频干涉条纹, 8k分辨率, 极致细节, security printing pattern, "
                                          "intricate guilloche, banknote style, fractal geometry, vector line art, holographic texture, high contrast, best quality"
        },
        "parameters": {
            "size": "1024*1024"
        }
    }

    try:
        # 1. 提交生成任务
        submit_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis"
        response = requests.post(submit_url, headers=headers, json=payload, timeout=30)
        res_json = response.json()

        if "output" not in res_json or "task_id" not in res_json["output"]:
            return {"status": "error", "message": "阿里云任务提交失败", "raw": res_json}

        task_id = res_json["output"]["task_id"]
        print(f"[AIGC] 任务提交成功，ID: {task_id}，正在轮询...")

        # 2. 轮询结果
        aliyun_img_url = ""
        for i in range(15):
            await asyncio.sleep(2)
            check_url = f"https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"
            check_resp = requests.get(check_url, headers={"Authorization": f"Bearer {DASHSCOPE_API_KEY}"})
            check_data = check_resp.json()

            if "output" in check_data and "task_status" in check_data["output"]:
                status = check_data["output"]["task_status"]
                if status == "SUCCEEDED":
                    aliyun_img_url = check_data["output"]["results"][0]["url"]
                    print(f"[AIGC] 底纹生成成功！开始合成二维码...")
                    break
                elif status == "FAILED":
                    return {"status": "error", "message": "阿里云生成失败"}

        if not aliyun_img_url:
            return {"status": "timeout", "message": "生成底纹超时"}
        # 3. 下载阿里云生成的底纹
        bg_response = requests.get(aliyun_img_url)
        bg_img = Image.open(BytesIO(bg_response.content)).convert("RGBA")
        try_count = random.randint(0, 3)
        # 4. 生成溯源二维码
        # 模拟一个溯源链接
        trace_code = f"TRACE_{int(time.time())}"
        # 构造你想要扫码看到的文字,用小红书扫码显示效果最好，微信和QQ都不支持显示文本内容
        qr_text = f"【智衣盾溯源认证】\n商品ID: ITEM_{int(time.time())}\n状态: 正品保证\n历史试穿人数: {try_count}人"
        qr = qrcode.QRCode(box_size=10, border=1)
        # 把文字直接塞进二维码
        qr.add_data(qr_text)
        qr.make(fit=True)
        qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGBA")

        # 5. 合成图片 (把二维码贴在正中间)
        # 调整二维码大小为底纹的 1/4 宽
        target_qr_width = int(bg_img.width * 0.25)
        scale_ratio = target_qr_width / qr_img.width
        new_size = (target_qr_width, int(qr_img.height * scale_ratio))
        qr_img = qr_img.resize(new_size, Image.Resampling.LANCZOS)

        # 计算居中位置
        offset_x = (bg_img.width - qr_img.width) // 2
        offset_y = (bg_img.height - qr_img.height) // 2

        # 粘贴
        bg_img.paste(qr_img, (offset_x, offset_y))

        # 6. 保存到本地 static 文件夹
        if not os.path.exists("static"):
            os.makedirs("static")

        filename = f"final_{trace_code}.png"
        save_path = os.path.join("static", filename)
        bg_img.save(save_path)

        final_url = f"{BASE_URL }/static/{filename}"

        print(f"[AIGC] 合成完毕！最终图片: {final_url}")

        return {
            "status": "success",
            "image_url": final_url,
            "message": "防伪溯源贴已生成（底纹+二维码）"
        }

    except Exception as e:
        print(f"[AIGC] 系统错误: {e}")
        return {"status": "error", "message": str(e)}
class RiskInput(BaseModel):
    user_id: str
    tag_damaged: bool  # 外部输入的：防伪贴是否损坏
    yolo_defects: list  # YOLO 传过来的瑕疵列表


@app.post("/risk_assessment")
async def risk_assessment(input_data: RiskInput):
    uid = input_data.user_id

    # 1. 【核心修改】先检查用户是否存在，不存在则初始化并存入 DB
    if uid not in MOCK_DB:
        # 真正地把新用户存进字典里
        MOCK_DB[uid] = {
            "score": 80,
            "level": "B",
            "tags": ["普通用户"]
        }
        print(f"--- 新用户 {uid} 已初始化入库 ---")

    # 2. 现在可以放心地引用了，因为 MOCK_DB[uid] 一定存在
    # 注意：这里不要用 get 了，直接取引用，这样 user_info 指向的就是 DB 里的真实数据
    user_info = MOCK_DB[uid]
    S_old = user_info["score"]

    # --- 下面的算法逻辑保持不变 ---
    # ... (中间的计算代码不用动) ...

    # 3. 行为分 (假设卡期退货扣分)
    S_behavior = 60

    # 2. 视觉分
    if input_data.tag_damaged:
        S_visual = 0
        alpha = 0.5
    else:
        S_visual = 100 if not input_data.yolo_defects else 50
        alpha = 0.2

        # 3. 价值分
    S_value = 40

    S_current = (0.4 * S_behavior) + (0.4 * S_visual) + (0.2 * S_value)

    # --- 第二层算法 ---
    S_new = round((1 - alpha) * S_old + alpha * S_current, 1)

    # 更新等级
    level_new = "S" if S_new >= 90 else ("B" if S_new >= 80 else "C")

    MOCK_DB[uid]["score"] = S_new
    MOCK_DB[uid]["level"] = level_new

    # 【关键】把内存里的新数据，写回到硬盘的 json 文件里
    save_db(MOCK_DB)

    # 打印一下证明保存成功了
    print(f"当前数据库状态 [{uid}]: {MOCK_DB[uid]}")

    return {
        "status": "success",
        "user_id": uid,
        "calculation_process": {
            "S_old": S_old,
            "S_current": S_current,
            "alpha_used": alpha,
            "formula": f"(1-{alpha})*{S_old} + {alpha}*{S_current}"
        },
        "result": {
            "score_new": S_new,
            "level_new": level_new,
            "deduction_reason": "核心防伪贴已物理损坏" if input_data.tag_damaged else "检出穿着痕迹",
            "suggested_action": "建议拒退并降级处理" if S_new < 80 or input_data.tag_damaged else "建议通过"
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8501)