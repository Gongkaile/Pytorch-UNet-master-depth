import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from rasterio.coords import BoundingBox
from tqdm import tqdm
from unet import UNet

# ============================
# 需要你修改的部分：路径
# ============================
sar_tif = r"E:\SAR涌浪识别\image-04\SAR影像数据\yz05-sea-clip.tif"

lambda_512_tif = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-512-wavelength-10m.tif"
kx_512_tif      = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-512-kx-10m.tif"
ky_512_tif      = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-512-ky-10m.tif"

lambda_256_tif = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-256-wavelength-10m.tif"
kx_256_tif      = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-256-kx-10m.tif"
ky_256_tif      = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-256-ky-10m.tif"

lambda_128_tif = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-128-wavelength-10m.tif"
kx_128_tif      = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-128-kx-10m.tif"
ky_128_tif      = r"E:\SAR涌浪识别\image-04\数据集构建\yz05-128-ky-10m.tif"

model_path = r"./checkpoints/best_model.pth"
output_tif = r"E:\SAR涌浪识别\image-04\水深输出结果\yz05-depth.tif"

patch_size = 256
stride = 8        # 16 与 8已经没有差别了

# ============================
# 1. 打开所有通道
# ============================
feature_paths = [
    sar_tif,
    lambda_512_tif, kx_512_tif, ky_512_tif,
    lambda_256_tif, kx_256_tif, ky_256_tif,
    lambda_128_tif, kx_128_tif, ky_128_tif,
]

feature_srcs = [rasterio.open(p) for p in feature_paths]

# ============================
# 2. 计算公共最小范围
# ============================
def intersect_bounds(b1: BoundingBox, b2: BoundingBox):
    return BoundingBox(
        left=max(b1.left, b2.left),
        bottom=max(b1.bottom, b2.bottom),
        right=min(b1.right, b2.right),
        top=min(b1.top, b2.top)
    )

common_bounds = feature_srcs[0].bounds
for src in feature_srcs[1:]:
    common_bounds = intersect_bounds(common_bounds, src.bounds)

print("公共最小范围：", common_bounds)

# ============================
# 3. 以 SAR 为基准网格
# ============================
ref = feature_srcs[0]
ref_transform = ref.transform
ref_crs = ref.crs

common_window = rasterio.windows.from_bounds(
    *common_bounds,
    transform=ref_transform
)

H = int(common_window.height)
W = int(common_window.width)
print("公共区域像素大小：", W, H)

# ============================
# 4. 读取整块区域的多通道输入
# ============================
channels = []
for src in feature_srcs:
    arr = src.read(1, window=common_window).astype("float32")
    channels.append(arr)

X = np.stack(channels, axis=0)   # (10, H, W)
print("输入影像 shape:", X.shape)

# ============================
# 5. 加载模型
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(n_channels=10, n_classes=1)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ============================
# 6. 创建输出矩阵
# ============================
pred_full = np.zeros((H, W), dtype="float32")
count_map = np.zeros((H, W), dtype="float32")

# ============================
# 7. 滑窗预测
# ============================
with torch.no_grad():
    for row in tqdm(range(0, H - patch_size + 1, stride)):
        for col in range(0, W - patch_size + 1, stride):

            patch = X[:, row:row+patch_size, col:col+patch_size]
            patch_tensor = torch.tensor(patch, dtype=torch.float32).unsqueeze(0).to(device)

            pred = model(patch_tensor).squeeze().cpu().numpy()

            pred_full[row:row+patch_size, col:col+patch_size] += pred
            count_map[row:row+patch_size, col:col+patch_size] += 1

# ============================
# 8. 平均重叠区域
# ============================
pred_full /= np.maximum(count_map, 1)

# ============================
# 9. 保存为 GeoTIFF
# ============================
profile = ref.profile
profile.update({
    "height": H,
    "width": W,
    "transform": rasterio.windows.transform(common_window, ref_transform),
    "count": 1,
    "dtype": "float32"
})

with rasterio.open(output_tif, "w", **profile) as dst:
    dst.write(pred_full, 1)

print("预测完成！输出保存到：", output_tif)

# 关闭文件
for src in feature_srcs:
    src.close()
