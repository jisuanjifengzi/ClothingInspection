---

# 🛡️ 智衣盾 (ZhiYiDun) - 商家端专属智能风控助手

> **Intelligent Risk Management & Defect Detection System for Clothing E-commerce**

## 📖 项目介绍 (Introduction)

**智衣盾** 是一款专为服装电商商家设计的智能风控与质检系统后端。它解决了传统电商退货场景中“瑕疵判定难、恶意退货多、证据留存弱”的痛点。

本项目采用 **YOLOv11** 进行高精度的服装瑕疵检测（污渍、破洞、褶皱），并结合多维度**信用评分算法**，为商家提供实时的退货风险评估与决策支持。

## ✨ 核心功能 (Key Features)

### 1. 👁️ AI 智能视觉质检 (AI Visual Inspection)

基于微调的 YOLOv11 模型，支持多种瑕疵的精细化检测：

* **污渍 (Stain)**：高精度识别（S级，mAP50 > 0.96）。
* **褶皱 (Wrinkle)**：基于工业数据集微调，识别试穿痕迹（A级，mAP50 > 0.83）。
* **破洞 (Hole)**：采用**动态阈值策略 (Dynamic Thresholding)**，有效解决微小目标漏检问题。

### 2. 🧠 多维风控评估引擎 (Risk Assessment Engine)

独创的三层风控算法，计算用户的实时信用分与等级：

* **行为分**：分析历史退货率、卡期退货等行为。
* **视觉分**：结合 YOLO 检测结果（如防伪扣是否损坏、是否有污渍）。
* **价值分**：根据商品客单价进行加权。
* **信誉迭代**：支持数据持久化（JSON DB），记录用户信誉成长曲线。

### 3. 💾 轻量级数据持久化

* 内置基于 JSON 的轻量级数据库，支持数据读写与热更新，无缝模拟真实数据库交互，确保服务器重启后数据不丢失。

---

## 🛠️ 技术栈 (Tech Stack)

* **核心语言**: Python 3.9
* **Web 框架**: FastAPI + Uvicorn
* **计算机视觉**: Ultralytics YOLOv11, OpenCV
* **数据处理**: NumPy, Pandas
* **数据验证**: Pydantic

---

## 📂 目录结构 (Directory Structure)

```plaintext
ClothingInspection/
├── datasets/                # 数据集目录 (Train/Val/Test)
├── runs/
│   └── detect/
│       └── Final_Model_V5/  # 训练好的模型权重 (best.pt)
├── server.py                # 后端主程序 (FastAPI App)
├── data.json                # 模拟数据库文件 (自动生成)
├── requirements.txt         # 项目依赖库
└── README.md                # 项目文档

```

---

## 🚀 快速开始 (Quick Start)

### 1. 克隆项目

```bash
git clone https://github.com/YourUsername/ClothingInspection.git
cd ClothingInspection

```

### 2. 环境配置

建议使用 Conda 创建独立环境：

```bash
conda create -n zhiyidun python=3.9
conda activate zhiyidun

```

### 3. 安装依赖

**注意**：由于 NumPy 版本兼容性问题，请严格按照以下顺序安装：

```bash
pip install -r requirements.txt
# 如果遇到报错，请确保安装了兼容版本的 NumPy
pip install "numpy<2.0"

```

### 4. 启动后端服务

```bash
uvicorn server:app --reload

```

服务启动后，Swagger API 文档地址：`http://127.0.0.1:8000/docs`

---

## 🔌 API 接口说明 (API Usage)

### 1. 服装瑕疵检测 (`/YOLODect`)

接收上传的图片，返回瑕疵检测结果与标记后的图片。

* **Method**: `POST`
* **策略**:
* 污渍 (`stain`)：高置信度阈值 (0.5)，防止误报。
* 破洞 (`hole`)：低置信度阈值 (0.25)，利用代码逻辑补救 Recall，防止漏检。



### 2. 风险评估 (`/risk_assessment`)

根据用户 ID 和质检结果计算信用分。

* **Method**: `POST`
* **Input Example**:

```json
{
  "user_id": "user_123",
  "tag_damaged": false,
  "yolo_defects": ["stain"]
}

```

* **Output**: 返回更新后的 `score` (分数) 和 `level` (等级：S/A/B/C)。

---

## 📊 模型性能 (Model Performance)

基于 `Final_Merged_Dataset_v3` 数据集的训练结果：

| Class | Precision | Recall | mAP50 | 备注 |
| --- | --- | --- | --- | --- |
| **All** | 0.78 | 0.75 | 0.79 | 综合表现优秀 |
| **Stain** | 0.94 | 0.95 | **0.96** | 极高精度，商业可用 |
| **Wrinkle** | 0.72 | 0.78 | **0.83** | 较好识别试穿痕迹 |
| **Hole** | 0.67 | 0.52 | 0.57 | 已通过后端逻辑优化召回率 |

---

## 🤝 贡献与联系 (Contact)

本项目由 **[Jensen-Yang-CN]** 开发。
如有问题，欢迎提交 Issue 或联系邮箱：`1719369817@qq.com`

---
