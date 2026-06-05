import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

# ============================
# 用户配置
# ============================
feature_paths = [
    r"E:\SAR涌浪识别\SAR数据\pr输出结果-211107\归一化输出\vv_norm.tif",
    r"E:\SAR涌浪识别\SAR数据\pr输出结果-211107\归一化输出\vh_norm.tif",
    r"E:\SAR涌浪识别\SAR数据\pr输出结果-211107\归一化输出\pr_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-256-wavelength-10m.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-192-wavelength-10m.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-128-wavelength-10m.tif"
]

model_path = r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp5\weights\best_overall.pth"
out_tif = r"E:\SAR涌浪识别\image-06\水深输出结果\dl-depth-128-01.tif"

patch_size = 256
stride = 128

# ============================
# 1. 加载模型（与你训练时完全一致）
# ============================
from unet import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = UNet(n_channels=6, n_classes=1, bilinear=False)
state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

# ============================
# 2. 打开所有特征通道
# ============================
srcs = [rasterio.open(p) for p in feature_paths]
ref = srcs[0]

H, W = ref.height, ref.width
transform = ref.transform
crs = ref.crs

print(f"影像尺寸：{W} × {H}")

# ============================
# 3. 输出数组（float32）
# ============================
pred_map = np.zeros((H, W), dtype=np.float32)
count_map = np.zeros((H, W), dtype=np.float32)

# ============================
# 4. 滑窗预测
# ============================
rows = list(range(0, H - patch_size + 1, stride))
cols = list(range(0, W - patch_size + 1, stride))

print("开始滑窗预测...")

for r in tqdm(rows):
    for c in cols:

        # 读取 6 通道 patch
        patches = []
        for src in srcs:
            patch = src.read(1, window=Window(c, r, patch_size, patch_size)).astype("float32")
            patches.append(patch)

        X = np.stack(patches, axis=0)  # (6, H, W)
        X = torch.from_numpy(X).unsqueeze(0).to(device)  # (1, 6, H, W)

        with torch.no_grad():
            pred = model(X).cpu().numpy()[0, 0]  # (H, W)

        # 累加到输出图
        pred_map[r:r+patch_size, c:c+patch_size] += pred
        count_map[r:r+patch_size, c:c+patch_size] += 1

# ============================
# 5. 平均重叠区域
# ============================
pred_map[count_map > 0] /= count_map[count_map > 0]

# ============================
# 6. 保存 GeoTIFF
# ============================
profile = ref.profile
profile.update({
    "count": 1,
    "dtype": "float32",
    "compress": "lzw"
})

os.makedirs(os.path.dirname(out_tif), exist_ok=True)

with rasterio.open(out_tif, "w", **profile) as dst:
    dst.write(pred_map, 1)

print("预测完成！输出保存到：", out_tif)
