import os
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from tqdm import tqdm
import geopandas as gpd
from unet import UNet

# ============================
# 输入路径
# ============================
vv_tif = r"E:\SAR涌浪识别\image-08\SAR归一化数据\VV-180304_norm.tif"
lambda_256_tif = r"E:\SAR涌浪识别\image-08\数据集构建\180304\smooth-wavelength\180304-256-square-2.tif"
lambda_192_tif = r"E:\SAR涌浪识别\image-08\数据集构建\180304\smooth-wavelength\180304-192-square-2.tif"
lambda_128_tif = r"E:\SAR涌浪识别\image-08\数据集构建\180304\smooth-wavelength\180304-128-square-2.tif"

common_shp = r"E:\SAR涌浪识别\image-08\linear\study-area.shp"   # 共同有效区域 shp
weight_path = r"D:\deeplearning\Pytorch-UNet-master-depth\exp\exp31\weights\best_overall.pth"
out_tif = r"E:\SAR涌浪识别\image-08\水深输出结果\180304-unet-square-31.tif"

patch_size = 256
stride = 64

# ============================
# 打开四个通道
# ============================
feature_paths = [vv_tif, lambda_256_tif, lambda_192_tif, lambda_128_tif]
feature_srcs = [rasterio.open(p) for p in feature_paths]

# ============================
# 求四通道共同有效区域（严格重叠）
# ============================
def intersect_bounds(b1, b2):
    return rasterio.coords.BoundingBox(
        left=max(b1.left, b2.left),
        bottom=max(b1.bottom, b2.bottom),
        right=min(b1.right, b2.right),
        top=min(b1.top, b2.top)
    )

common_bounds = feature_srcs[0].bounds
for src in feature_srcs[1:]:
    common_bounds = intersect_bounds(common_bounds, src.bounds)

ref = feature_srcs[0]

common_window = rasterio.windows.from_bounds(
    *common_bounds,
    transform=ref.transform
)

H = int(common_window.height)
W = int(common_window.width)
print("共同区域尺寸：", H, W)

# ============================
# 读取 shp → 栅格化 mask
# ============================
print("读取并栅格化 shp mask...")

gdf = gpd.read_file(common_shp)

full_mask = rasterize(
    [(geom, 1) for geom in gdf.geometry],
    out_shape=(ref.height, ref.width),
    transform=ref.transform,
    fill=0,
    dtype="uint8"
)

# 裁剪到共同区域
row0 = int(round(common_window.row_off))
col0 = int(round(common_window.col_off))

mask = full_mask[
    row0 : row0 + H,
    col0 : col0 + W
]

# ============================
# 滑窗坐标
# ============================
rows = list(range(0, H - patch_size + 1, stride))
cols = list(range(0, W - patch_size + 1, stride))
cols_sym = cols[:len(cols)//2] + cols[:len(cols)//2-1:-1]

# ============================
# 加载模型
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(n_channels=4, n_classes=1).to(device)
model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval()

# ============================
# 输出矩阵
# ============================
pred_map = np.zeros((H, W), dtype=np.float32)
count_map = np.zeros((H, W), dtype=np.float32)

# ============================
# 预测函数（带 shp mask）
# ============================
def predict_patch(row, col):
    patch_mask = mask[row:row+patch_size, col:col+patch_size]

    # patch 内有效像素比例 < 95% → 跳过
    if patch_mask.mean() < 0.95:
        return

    win = Window(
        col + common_window.col_off,
        row + common_window.row_off,
        patch_size,
        patch_size
    )

    channels = []
    for src in feature_srcs:
        patch = src.read(1, window=win).astype("float32")

        if patch.shape != (patch_size, patch_size):
            return
        if np.isnan(patch).any():
            return

        channels.append(patch)

    X = np.stack(channels, axis=0)
    X = torch.from_numpy(X).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(X).squeeze().cpu().numpy()

    valid_idx = (patch_mask == 1)

    pred_map[row:row+patch_size, col:col+patch_size][valid_idx] += pred[valid_idx]
    count_map[row:row+patch_size, col:col+patch_size][valid_idx] += 1

# ============================
# 开始预测
# ============================
print("开始预测...")

for col in tqdm(cols_sym, desc="Top Edge"):
    predict_patch(0, col)

for col in tqdm(cols_sym, desc="Bottom Edge"):
    predict_patch(rows[-1], col)

for row in tqdm(rows, desc="Left Edge"):
    predict_patch(row, 0)

for row in tqdm(rows, desc="Right Edge"):
    predict_patch(row, cols[-1])

for row in tqdm(rows, desc="Internal Rows"):
    for col in cols_sym:
        predict_patch(row, col)

# ============================
# 融合
# ============================
print("预测完成，开始融合...")

count_map[count_map == 0] = 1
final_pred = pred_map / count_map

# mask 外区域设为 NaN
final_pred[mask == 0] = np.nan

# ============================
# 保存结果
# ============================
profile = ref.profile
profile.update({
    "height": H,
    "width": W,
    "count": 1,
    "dtype": "float32",
    "transform": ref.window_transform(common_window)
})

with rasterio.open(out_tif, "w", **profile) as dst:
    dst.write(final_pred.astype("float32"), 1)

print("预测水深已保存：", out_tif)
