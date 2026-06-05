import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from unet import UNet

# ============================================================
# ⭐ 用户配置
# ============================================================

feature_paths = [
    r"E:\SAR涌浪识别\image-06\数据集构建\归一化输出\vv_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\归一化输出\vh_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\归一化输出\pr_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-256-wavelength-10m.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-192-wavelength-10m.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-128-wavelength-10m.tif"
]

model_paths = {
    "overall":   r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp5\weights\best_overall.pth",
    "0_40":      r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp5\weights\best_0_40.pth",
    "40_70":     r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp5\weights\best_40_70.pth",
    "70_100":    r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp5\weights\best_70_100.pth",
}

out_tif = r"E:\SAR涌浪识别\image-06\水深输出结果\dl-depth-fusion-adaptive-64.tif"

patch_size = 256
stride = 64

# ============================================================
# ⭐ 加载模型
# ============================================================

def load_model(weight_path, device):
    model = UNet(n_channels=6, n_classes=1, bilinear=False)
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

models = {k: load_model(v, device) for k, v in model_paths.items()}

# ============================================================
# ⭐ 打开所有特征通道
# ============================================================

srcs = [rasterio.open(p) for p in feature_paths]
ref = srcs[0]

H, W = ref.height, ref.width
print(f"影像尺寸：{W} × {H}")

# ============================================================
# ⭐ 四模型预测图
# ============================================================

pred_maps = {
    "overall":   np.zeros((H, W), dtype=np.float32),
    "0_40":      np.zeros((H, W), dtype=np.float32),
    "40_70":     np.zeros((H, W), dtype=np.float32),
    "70_100":    np.zeros((H, W), dtype=np.float32),
}

count_map = np.zeros((H, W), dtype=np.float32)

# ============================================================
# ⭐ 滑窗预测
# ============================================================

rows = list(range(0, H - patch_size + 1, stride))
cols = list(range(0, W - patch_size + 1, stride))

print("开始滑窗预测...")

for r in tqdm(rows):
    for c in cols:

        patches = []
        for src in srcs:
            patch = src.read(1, window=Window(c, r, patch_size, patch_size)).astype("float32")
            patches.append(patch)

        X = np.stack(patches, axis=0)
        X = torch.from_numpy(X).unsqueeze(0).to(device)

        with torch.no_grad():
            for key, model in models.items():
                pred = model(X).cpu().numpy()[0, 0]
                pred_maps[key][r:r+patch_size, c:c+patch_size] += pred

        count_map[r:r+patch_size, c:c+patch_size] += 1

# ============================================================
# ⭐ 平均重叠区域
# ============================================================

for key in pred_maps:
    pred_maps[key][count_map > 0] /= count_map[count_map > 0]

pred_overall   = pred_maps["overall"]
pred_0_40      = pred_maps["0_40"]
pred_40_70     = pred_maps["40_70"]
pred_70_100    = pred_maps["70_100"]

# ============================================================
# ⭐ 方案一：模型一致性自适应选择
# ============================================================

print("开始模型一致性自适应融合...")

# 计算每个模型与 overall 的差异
err_0_40   = np.abs(pred_0_40   - pred_overall)
err_40_70  = np.abs(pred_40_70  - pred_overall)
err_70_100 = np.abs(pred_70_100 - pred_overall)

# 选择误差最小的模型
best_idx = np.argmin(
    np.stack([err_0_40, err_40_70, err_70_100], axis=0),
    axis=0
)

# 0 → 0_40, 1 → 40_70, 2 → 70_100
final_map = np.zeros((H, W), dtype=np.float32)
final_map[best_idx == 0] = pred_0_40[best_idx == 0]
final_map[best_idx == 1] = pred_40_70[best_idx == 1]
final_map[best_idx == 2] = pred_70_100[best_idx == 2]

# ============================================================
# ⭐ 空间一致性抑制（避免跳变）
# ============================================================

print("应用空间一致性抑制...")

kernel = np.ones((3, 3), dtype=np.int32)

# 统计邻域内的模型选择一致性
from scipy.signal import convolve2d

# 每个模型的选择掩膜
mask0 = (best_idx == 0).astype(np.int32)
mask1 = (best_idx == 1).astype(np.int32)
mask2 = (best_idx == 2).astype(np.int32)

# 3×3 邻域一致性
cons0 = convolve2d(mask0, kernel, mode="same", boundary="symm")
cons1 = convolve2d(mask1, kernel, mode="same", boundary="symm")
cons2 = convolve2d(mask2, kernel, mode="same", boundary="symm")

# 如果邻域内没有明显主导模型 → 使用 overall
dominant = np.maximum.reduce([cons0, cons1, cons2])
unstable = dominant < 5   # 少于 5 个邻域像素一致 → 不稳定

final_map[unstable] = pred_overall[unstable]

# ============================================================
# ⭐ 保存结果
# ============================================================

profile = ref.profile
profile.update({
    "count": 1,
    "dtype": "float32",
    "compress": "lzw"
})

os.makedirs(os.path.dirname(out_tif), exist_ok=True)

with rasterio.open(out_tif, "w", **profile) as dst:
    dst.write(final_map.astype(np.float32), 1)

print("自适应融合完成！输出保存到：", out_tif)
