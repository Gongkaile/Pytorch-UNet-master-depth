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
    r"E:\SAR涌浪识别\image-06\数据集构建\归一化输出\vv_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\归一化输出\vh_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\归一化输出\pr_norm.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-256-wavelength-10m.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-192-wavelength-10m.tif",
    r"E:\SAR涌浪识别\image-06\数据集构建\dl-128-wavelength-10m.tif"
]

model_path = r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp3\weights\best_model.pth"
out_tif = r"E:\SAR涌浪识别\image-06\水深输出结果\dl-depth-16.tif"

patch_size = 256
stride = 64   # 与数据集构建一致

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
# 3. 输出数组
# ============================
pred_map = np.zeros((H, W), dtype=np.float32)
count_map = np.zeros((H, W), dtype=np.float32)

# ============================
# 4. 生成滑窗索引（完全复刻你的数据集构建）
# ============================
rows = list(range(0, H - patch_size, stride))
cols = list(range(0, W - patch_size, stride))

cols_sym = cols[:len(cols)//2] + cols[:len(cols)//2-1:-1]

# ============================
# ⭐ 统一预测函数
# ============================
def predict_patch(r, c):
    patches = []
    for src in srcs:
        patch = src.read(1, window=Window(c, r, patch_size, patch_size)).astype("float32")
        patches.append(patch)

    X = np.stack(patches, axis=0)
    X = torch.from_numpy(X).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(X).cpu().numpy()[0, 0]

    pred_map[r:r+patch_size, c:c+patch_size] += pred
    count_map[r:r+patch_size, c:c+patch_size] += 1

# ============================
# ⭐ 1. 顶边
# ============================
print("预测：顶边")
for c in tqdm(cols_sym):
    predict_patch(0, c)

# ============================
# ⭐ 2. 底边
# ============================
print("预测：底边")
bottom_row = rows[-1]
for c in tqdm(cols_sym):
    predict_patch(bottom_row, c)

# ============================
# ⭐ 3. 左边
# ============================
print("预测：左边")
for r in tqdm(rows):
    predict_patch(r, 0)

# ============================
# ⭐ 4. 右边
# ============================
print("预测：右边")
right_col = cols[-1]
for r in tqdm(rows):
    predict_patch(r, right_col)

# ============================
# ⭐ 5. 内部区域
# ============================
print("预测：内部区域")
for r in tqdm(rows):
    for c in cols_sym:
        predict_patch(r, c)

# ============================
# 6. 重叠区域平均
# ============================
pred_map[count_map > 0] /= count_map[count_map > 0]

# ============================
# 7. 保存 GeoTIFF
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
