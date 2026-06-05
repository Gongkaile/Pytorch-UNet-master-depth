# 🌊 SAR-UNet：基于 U-Net 的 SAR 影像水深反演

[![PyTorch](https://img.shields.io/badge/PyTorch-v1.13+-red.svg?logo=PyTorch&style=for-the-badge)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-v3.8+-blue.svg?logo=python&style=for-the-badge)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-GPLv3-green.svg?style=for-the-badge)](./LICENSE)

基于 PyTorch 的 U-Net 深度学习模型，利用 **SAR（合成孔径雷达）影像** 和 **海浪参数（波长、波向等）** 反演近岸水深。将语义分割经典架构改造为像素级回归任务，实现端到端的水深预测。

---

## 📖 项目简介

本项目源自 [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet)（Carvana 图像分割挑战赛），在其 U-Net 基础架构之上进行了以下改造：

- **任务转换**：从二值语义分割 → 单通道水深回归
- **输入扩展**：支持 1/4/6/10 通道的多源遥感数据输入（SAR 后向散射 + 多尺度海浪波长/波向）
- **损失函数**：支持 L1 Loss、MSE Loss、SmoothL1 Loss 用于连续值回归
- **评估指标**：MAE（平均绝对误差）、RMSE（均方根误差）、Bias（偏差）、R²（决定系数）
- **滑窗推理**：支持对大范围 SAR 影像进行重叠滑窗预测，自动拼接输出 GeoTIFF

### 模型架构

采用经典 U-Net 对称编解码结构，包含 4 次下采样和 4 次上采样，跳跃连接保留空间细节：

```
输入 (C×H×W)
  ├─ DoubleConv → 64 通道
  ├─ Down(64→128) → Down(128→256) → Down(256→512) → Down(512→1024)
  └─ Up(1024→512) → Up(512→256) → Up(256→128) → Up(128→64) → OutConv → 输出 (1×H×W)
```

---

## 📁 项目结构

```
├── unet/                       # U-Net 模型定义
│   ├── __init__.py
│   ├── unet_parts.py           # DoubleConv, Down, Up, OutConv 模块
│   └── unet_model.py           # 完整 U-Net 组装
├── utils/                      # 工具模块
│   ├── __init__.py
│   ├── data_loading.py         # SAR-Wave 数据集加载器
│   ├── dice_score.py           # Dice 系数计算（原分割任务）
│   └── utils.py                # 可视化工具
├── train.py                    # 训练入口（1 通道，基础版）
├── train-depth.py              # 训练入口（6 通道，含自动实验管理）
├── train-physical-4.py         # 训练入口（4 通道变体）
├── train-physical-8.py         # 训练入口（8 通道变体）
├── predict.py                  # 分割预测（原始 Carvana 任务）
├── SAR水深预测-4.py             # 4 通道水深推理脚本
├── SAR水深预测-6.py             # 6 通道水深推理脚本
├── SAR水深预测-10.py            # 10 通道水深推理脚本（滑窗拼接）
├── SAR水深预测-6-多模型融合-空间一致性抑制.py  # 多模型融合推理
├── SAR水深预测-6-左到右-单一模型.py         # 方向约束推理
├── evaluate.py                 # Dice 评估（原始分割任务）
├── hubconf.py                  # PyTorch Hub 入口
├── requirements.txt            # Python 依赖
├── Dockerfile                  # Docker 镜像
├── scripts/                    # 数据下载脚本
├── data/                       # Carvana 数据集占位
├── dataset-wave/               # SAR-海浪训练数据 (.npy 格式)
└── .github/workflows/          # CI/CD 配置
```

---

## 🚀 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate   # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装 PyTorch（根据你的 CUDA 版本选择）
# https://pytorch.org/get-started/locally/

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 准备数据

训练数据需按照以下结构组织（`.npy` 格式）：

```
dataset/
├── train/
│   ├── X/                  # 输入特征（SAR + 海浪参数）
│   │   ├── patch_001.npy   # shape: (C, 256, 256)
│   │   └── ...
│   └── Y/                  # 标签水深
│       ├── patch_001.npy   # shape: (256, 256)
│       └── ...
└── val/
    ├── X/
    │   └── ...
    └── Y/
        └── ...
```

> **注意**：X 和 Y 文件夹内的文件名需一一对应，通道数 C 取决于你使用的训练脚本（`train.py` 使用 1 通道，`train-depth.py` 使用 6 通道）。

### 3. 开始训练

```bash
# 基础训练（1 通道输入，SmoothL1 Loss）
python train.py

# 进阶训练（6 通道输入，自动实验管理）
python train-depth.py
```

训练时可修改脚本顶部 `PARAMS` 字典调整超参数：

```python
PARAMS = {
    "epochs": 200,           # 训练轮数
    "batch_size": 4,         # 批大小
    "learning_rate": 1e-4,   # 学习率
    "loss": "smoothl1",      # 损失函数: l1 / smoothl1 / mse
    "num_workers": 4,        # DataLoader 线程数
    "save_best_only": True,  # 仅保存最优模型
}
```

训练完成后，模型权重保存在 `checkpoints/` 或 `exp/expN/weights/` 目录下。

### 4. 模型推理

```bash
# 大范围 SAR 影像水深预测（10 通道滑窗推理）
python SAR水深预测-10.py

# 6 通道推理
python SAR水深预测-6.py

# 多模型融合推理
python SAR水深预测-6-多模型融合-空间一致性抑制.py
```

推理脚本输出 GeoTIFF 格式的水深图，可直接在 GIS 软件中打开。

---

## 📊 评估指标

| 指标 | 含义 | 越接近 0 越好 |
|------|------|:---:|
| **MAE** | 平均绝对误差 | ✅ |
| **RMSE** | 均方根误差 | ✅ |
| **Bias** | 偏差（预测均值 - 真值均值） | ✅ |
| **R²** | 决定系数 | 越接近 1 越好 |

---

## 🐳 Docker

```bash
# 构建镜像
docker build -t sar-unet .

# 运行容器（需 NVIDIA GPU）
docker run --rm --gpus all -it sar-unet
```

---

## 🔬 方法说明

### 核心思路

SAR 影像通过 Bragg 散射机制对海面毛细波敏感，而海浪的波长、波向等参数与水深存在物理关联（色散关系）。模型通过学习 SAR 后向散射系数与多尺度海浪参数（波长 λ、波数分量 kx/ky）到实测水深的非线性映射，隐式地捕捉这种物理关系。

### 关键技术点

1. **多尺度特征融合**：输入包含 512m、256m、128m 三种空间分辨率的波长和波数分量，增强对不同水深尺度的感知能力
2. **滑窗重叠推理**：对大范围影像采用重叠滑窗 + 加权平均的策略，消除拼接伪影
3. **空间一致性抑制**：多模型融合时引入空间一致性约束，平滑异常跳变
4. **混合精度训练**：支持 AMP（自动混合精度），降低显存占用

---

## 📚 依赖说明

核心依赖见 `requirements.txt`：

- `torch` ≥ 1.13
- `numpy`
- `matplotlib`
- `tqdm`
- `rasterio` — GeoTIFF 读写
- `scikit-learn` — 评估指标计算

---

## 📄 致谢与许可

- 原始 U-Net 论文：[U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) (Ronneberger et al., 2015)
- 基础代码框架来自 [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet)
- 本项目基于 **GNU General Public License v3.0** 开源，详见 [LICENSE](./LICENSE)

---

## ⚠️ 注意事项

- 模型输入输出均为 **单精度浮点数 (float32)**，水深值未经归一化，请根据实际数据范围调整
- 滑窗推理脚本中的文件路径为绝对路径，使用前请修改为你本地的数据路径
- 训练和验证的 X/Y `.npy` 文件需一一配对（按文件名排序后对应）
- 原始 Carvana 分割相关代码（`predict.py`、`evaluate.py`）保留在仓库中供参考
