# Human Segmentation (基于 YOLOv8 + MediaPipe)

这是一个用于**人体分割**和**人体部位分割（头部/躯干/左右臂/左右腿）**的 Python 工具，结合了：

- **YOLOv8 分割模型**（用于生成人体掩码）
- **MediaPipe 姿态估计**（用于提取骨骼关键点并划分人体部位）
- **拉普拉斯方差清晰度计算**（用于评估各个部位的清晰度）

## ✅ 功能

- 对图像中的人体进行分割并生成掩码
- 基于姿态估计将人体划分为 6 个部位：头/躯干/左臂/右臂/左腿/右腿
- 生成部位对应的彩色可视化结果
- 计算每个部位的清晰度并输出到文本文件
- 支持单张图像处理和批量文件夹处理

## 📦 目录结构

```
human_segmentation/
├─ model/
│  └─ yolov8l-seg.pt
├─ input/        # 放待处理图像
├─ output/       # 处理结果输出到此文件夹
├─ human_segmentation.py
├─ requirements.txt
└─ README.md
```

## 🧩 安装依赖

建议使用虚拟环境：

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

> 依赖列表包含：`opencv-python`、`numpy`、`tqdm`、`mediapipe`、`ultralytics` 等。

## 🚀 使用方式

### 单张图像

```bash
python human_segmentation.py --input path\to\image.jpg --output output --model model\yolov8l-seg.pt
```

### 批量处理文件夹

```bash
python human_segmentation.py --input input --output output --model model\yolov8l-seg.pt
```

### 可选参数

- `--no_visualize`：不生成可视化结果（仅输出掩码和部位图）。
- `--mask_only`：仅生成人体掩码，不做姿态估计和部位分割。

## 📁 结果文件说明

在 `output/` 中会生成：

- `*_human_mask.png`：人体掩码
- `*_segmented.png`：仅保留人体的分割图像
- `*_head.png`, `*_torso.png`, etc：各部位分割图（原图颜色保留）
- `*_colored_parts.png`：带彩色覆盖的部位分割图
- `*_sharpness.txt`：各部位清晰度结果
- `*_visualization.png`：姿态关键点 + 检测框 + 部位颜色叠加

## 🧠 原理概述

1. 读取图像并通过 YOLOv8 分割模型生成人体掩码
2. 使用 MediaPipe 提取姿态关键点
3. 基于关键点插值生成分割掩码（头/躯干/四肢）
4. 通过拉普拉斯算子计算每个部位的图像清晰度

## ⚠️ 常见问题

- 如果 `model/yolov8l-seg.pt` 不存在，请从 Ultralytics 官网或自己的训练模型替换该权重文件。
- 如果姿态估计失败，可能是图像中人体过小、遮挡严重或光照不足。

---

如需进一步增强分割精度（更细的人体部位 / 多人支持 / 关键点稳定性），请告诉我，我可以协助你改进算法。