from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO
import requests
import numpy as np
import cv2
import uvicorn
import os
import uuid
import json
import time
import qrcode
from PIL import Image
from io import BytesIO
import random
import asyncio
import base64

# ================= 配置区域 =================

DATA_FILE = "data.json"
MODEL_PATH = r'E:\CodeBase_YangJunJie\ClothingInspection\runs\detect\Final_Model_V6\weights\best.pt'
SAVE_DIR = "static"
# ⚠️ 注意：这里是你当前的 Cpolar 公网地址，重启 Cpolar 后记得更新！
BASE_URL = "https://50cefa6f.r5.cpolar.top"

# 阿里云 AIGC 配置
DASHSCOPE_API_KEY = "sk-ddf609475e3549f2ab75af0cff2b1a05"
AIGC_MODEL_NAME = "wanx2.1-t2i-turbo"

# ================= 初始化 =================

app = FastAPI()

# 确保保存目录存在
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory=SAVE_DIR), name="static")

# 加载 YOLO 模型
print(f"正在加载模型: {MODEL_PATH} ...")
try:
    model = YOLO(MODEL_PATH)
    print("✅ 模型加载完成！")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")


# ================= 数据库操作函数 =================

def load_db():
    """从 JSON 文件加载数据，如果文件不存在或为空，返回默认初始数据"""
    if not os.path.exists(DATA_FILE):
        # 默认初始数据
        return {
            "user_001": {"score": 95, "level": "S", "tags": ["优质老客", "极速退款"]},
            "user_002": {"score": 85, "level": "B", "tags": ["普通用户"]},
            "user_003": {"score": 50, "level": "C", "tags": ["高频退货", "曾撕标"]},
            "李四": {"score": 92, "level": "S", "tags": ["高定玩家", "极速退款"]}
        }
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError:
        return {}


def save_db(data):
    """将数据保存回 JSON 文件"""
    with open(DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# 初始化内存数据库
MOCK_DB = load_db()
# ================= 数据模型定义 =================

class ImageInput(BaseModel):
    image_url: str


class PromptInput(BaseModel):
    prompt: str


class CreditInput(BaseModel):
    user_id: str


class RiskInput(BaseModel):
    user_id: str
    tag_damaged: bool
    yolo_defects: list


# --- [新增] 信用更新/申诉 接口参数模型 ---
class CreditUpdateInput(BaseModel):
    user_id: str
    update_type: str  # 'appeal' (申诉) 或 'good_behavior' (良好表现)
    evidence_summary: str = "无"  # 证据备注


# ================= 接口实现 =================

# --- 1. 信用查询接口 ---
@app.post("/credit_query")
async def query_credit(input_data: CreditInput):
    uid = input_data.user_id
    # 如果用户不存在，返回一个默认的新用户状态，但不存入库（查的时候不建档）
    user_data = MOCK_DB.get(uid, {"score": 80, "level": "B", "tags": ["新用户"]})

    return {
        "status": "success",
        "user_id": uid,
        "data": user_data
    }


# --- 2. YOLO 微痕检测接口 ---
@app.post("/YOLODect")
async def detect(input_data: ImageInput):
    url = input_data.image_url.strip()
    print(f"[YOLO] 收到 URL: {url}")

    if not url.startswith("http"):
        return {"status": "error", "message": f"无效图片链接: {url}"}

    try:
        # 下载图片 (关闭代理以防报错)
        resp = requests.get(url, timeout=10, proxies={"http": None, "https": None})
        if resp.status_code != 200:
            return {"status": "error", "message": "无法下载图片"}

        image_array = np.asarray(bytearray(resp.content), dtype=np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img is None:
            return {"status": "error", "message": "图片解码失败"}

        # 推理
        results = model.predict(source=img, conf=0.4)
        result = results[0]

        # 解析结果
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

        # 保存结果图
        file_name = f"res_{uuid.uuid4()}.jpg"
        file_path = os.path.join(SAVE_DIR, file_name)
        cv2.imwrite(file_path, annotated_img)

        result_url = f"{BASE_URL}/static/{file_name}"

        return {
            "status": "success",
            "has_defect": has_defect,
            "defect_count": len(detections),
            "details": detections,
            "result_image": result_url
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


# --- 3. AIGC 防伪生成接口 ---
@app.post("/generate_texture")
async def generate_texture(input_data: PromptInput):
    print(f"[AIGC] 收到生成请求: {input_data.prompt}")

    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json",
        "X-DashScope-Async": "enable"
    }

    # 构造 V2 风格 Prompt (更强的防伪指令)
    payload = {
        "model": AIGC_MODEL_NAME,
        "input": {
            "prompt": input_data.prompt + ", 极其复杂的工业防伪纹理, 纽索纹, 分形几何艺术, 矢量线条, 钞票防伪底纹, 高频干涉条纹, 8k分辨率, security printing pattern, intricate guilloche, high contrast"
        },
        "parameters": {"size": "1024*1024"}
    }

    try:
        # 提交任务
        submit_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis"
        response = requests.post(submit_url, headers=headers, json=payload, timeout=30)
        res_json = response.json()

        if "output" not in res_json or "task_id" not in res_json["output"]:
            return {"status": "error", "message": "任务提交失败", "raw": res_json}

        task_id = res_json["output"]["task_id"]
        print(f"[AIGC] 任务ID: {task_id}，正在轮询...")

        # 轮询结果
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
                    break
                elif status == "FAILED":
                    return {"status": "error", "message": "生成失败"}

        if not aliyun_img_url:
            return {"status": "timeout", "message": "生成超时"}

        # 合成二维码
        bg_response = requests.get(aliyun_img_url)
        bg_img = Image.open(BytesIO(bg_response.content)).convert("RGBA")

        try_count = random.randint(0, 3)
        trace_code = f"TRACE_{int(time.time())}"
        qr_text = f"【智衣盾溯源认证】\n商品ID: {trace_code}\n状态: 正品保证\n历史试穿: {try_count}人"

        qr = qrcode.QRCode(box_size=10, border=1)
        qr.add_data(qr_text)
        qr.make(fit=True)
        qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGBA")

        # 调整大小并居中粘贴
        target_w = int(bg_img.width * 0.25)
        ratio = target_w / qr_img.width
        qr_img = qr_img.resize((target_w, int(qr_img.height * ratio)), Image.Resampling.LANCZOS)

        offset_x = (bg_img.width - qr_img.width) // 2
        offset_y = (bg_img.height - qr_img.height) // 2
        bg_img.paste(qr_img, (offset_x, offset_y))

        # 保存
        filename = f"final_{trace_code}.png"
        save_path = os.path.join(SAVE_DIR, filename)
        bg_img.save(save_path)

        final_url = f"{BASE_URL}/static/{filename}"
        return {"status": "success", "image_url": final_url}

    except Exception as e:
        print(f"[AIGC] 错误: {e}")
        return {"status": "error", "message": str(e)}


# --- 4. 风险评估与扣分接口 ---
@app.post("/risk_assessment")
async def risk_assessment(input_data: RiskInput):
    uid = input_data.user_id

    # 自动建档
    if uid not in MOCK_DB:
        MOCK_DB[uid] = {"score": 80, "level": "B", "tags": ["新用户"]}
        print(f"--- 新用户 {uid} 已初始化 ---")

    user_info = MOCK_DB[uid]
    S_old = user_info["score"]

    # 行为分 (默认)
    S_behavior = 60

    # 视觉分
    if input_data.tag_damaged:
        S_visual = 0
        alpha = 0.5  # 惩罚模式
    else:
        # 有污渍得50，无污渍得100
        S_visual = 50 if input_data.yolo_defects else 100
        alpha = 0.2

    # 价值分
    S_value = 40

    S_current = (0.4 * S_behavior) + (0.4 * S_visual) + (0.2 * S_value)

    # 信誉迭代
    S_new = round((1 - alpha) * S_old + alpha * S_current, 1)

    # 更新等级
    level_new = "S" if S_new >= 90 else ("B" if S_new >= 80 else "C")

    # 更新数据库
    MOCK_DB[uid]["score"] = S_new
    MOCK_DB[uid]["level"] = level_new
    if input_data.tag_damaged and "曾撕标" not in user_info.get("tags", []):
        if "tags" not in MOCK_DB[uid]: MOCK_DB[uid]["tags"] = []
        MOCK_DB[uid]["tags"].append("曾撕标")

    save_db(MOCK_DB)

    return {
        "status": "success",
        "user_id": uid,
        "result": {
            "score_new": S_new,
            "level_new": level_new,
            "deduction_reason": "防伪贴损毁" if input_data.tag_damaged else "检出瑕疵",
            "suggested_action": "建议拒退" if S_new < 80 else "通过"
        }
    }


# --- 5. [新增] 信用修复/申诉接口 ---
@app.post("/credit_update")
async def update_credit(input_data: CreditUpdateInput):
    uid = input_data.user_id

    # 检查用户
    if uid not in MOCK_DB:
        MOCK_DB[uid] = {"score": 80, "level": "B", "tags": ["新用户"]}

    current_score = MOCK_DB[uid]["score"]
    old_score = current_score
    change_log = ""

    # 根据类型调整
    if input_data.update_type == 'appeal':
        # 【申诉恢复】：大幅回血
        # 假设恢复到 80分 或 +20分
        new_score = min(100, current_score + 25)
        # 如果之前是C级，尽量让它回到B级以上
        if new_score < 80: new_score = 80

        change_log = f"申诉通过（证据：{input_data.evidence_summary}），信用强力回滚。"

        # 移除负面标签
        tags = MOCK_DB[uid].get("tags", [])
        if "曾撕标" in tags: tags.remove("曾撕标")
        MOCK_DB[uid]["tags"] = tags

    elif input_data.update_type == 'good_behavior':
        # 【良好履约】：小幅加分
        points = 5
        new_score = min(100, current_score + points)
        change_log = "近期履约良好，触发守约激励。"

        # 移除高频退货标签
        tags = MOCK_DB[uid].get("tags", [])
        if new_score >= 80 and "高频退货" in tags:
            tags.remove("高频退货")
        MOCK_DB[uid]["tags"] = tags

    else:
        return {"status": "error", "message": "无效的 update_type"}

    # 更新等级
    new_level = "S" if new_score >= 90 else ("B" if new_score >= 80 else "C")

    # 保存
    MOCK_DB[uid]["score"] = round(new_score, 1)
    MOCK_DB[uid]["level"] = new_level
    save_db(MOCK_DB)

    print(f"[Credit] 用户 {uid} 信用更新: {old_score} -> {new_score}")

    return {
        "status": "success",
        "user_id": uid,
        "update_result": {
            "old_score": old_score,
            "new_score": round(new_score, 1),
            "new_level": new_level,
            "reason": change_log
        }
    }


# ================= 启动 =================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8501)