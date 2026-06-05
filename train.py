import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from unet import UNet
from utils.data_loading import SARWaveDataset

# ============================================================
# ⭐⭐ 统一参数设置（你只需要改这里） ⭐⭐
# ============================================================

PARAMS = {
    "epochs": 200,               # 训练轮数
    "batch_size": 4,             # 批大小
    "learning_rate": 1e-4,       # 学习率
    "loss": "smoothl1",          # 可选：l1 / smoothl1 / mse
    "num_workers": 4,            # DataLoader 线程数
    "save_best_only": True,      # 只保存最优模型
}

# 数据路径
train_sar_dir = r"./dataset/train/X"
train_wave_dir = r"./dataset/train/Y"
val_sar_dir = r"./dataset/val/X"
val_wave_dir = r"./dataset/val/Y"

dir_checkpoint = Path('./checkpoints/')

# ============================================================
# ⭐⭐ 训练函数 ⭐⭐
# ============================================================

def train_model(model, device):

    # 读取参数
    epochs = PARAMS["epochs"]
    batch_size = PARAMS["batch_size"]
    learning_rate = PARAMS["learning_rate"]
    num_workers = PARAMS["num_workers"]

    # 选择损失函数
    if PARAMS["loss"].lower() == "l1":
        criterion = nn.L1Loss()
    elif PARAMS["loss"].lower() == "mse":
        criterion = nn.MSELoss()
    else:
        criterion = nn.SmoothL1Loss()   # 默认

    # 加载数据
    train_dataset = SARWaveDataset(train_sar_dir, train_wave_dir)
    val_dataset = SARWaveDataset(val_sar_dir, val_wave_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    logging.info(f"训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float('inf')

    # ============================================================
    # ⭐⭐ 训练循环 ⭐⭐
    # ============================================================
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0

        with tqdm(total=len(train_dataset), desc=f'Epoch {epoch}/{epochs}', unit='patch') as pbar:
            for sar, wave_true in train_loader:

                sar = sar.to(device=device, dtype=torch.float32)
                wave_true = wave_true.to(device=device, dtype=torch.float32)

                wave_pred = model(sar)
                loss = criterion(wave_pred, wave_true)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                pbar.update(sar.shape[0])
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

        logging.info(f"Epoch {epoch} Train Loss: {epoch_loss / len(train_dataset)}")

        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for sar, wave_true in val_loader:
                sar = sar.to(device=device, dtype=torch.float32)
                wave_true = wave_true.to(device=device, dtype=torch.float32)
                wave_pred = model(sar)
                val_loss += criterion(wave_pred, wave_true).item()

        val_loss /= len(val_dataset)
        logging.info(f"验证集 Loss: {val_loss}")

        # 保存最优模型
        if PARAMS["save_best_only"]:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), str(dir_checkpoint / 'best_model.pth'))
                logging.info(f"发现更优模型，已保存 best_model.pth")
        else:
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(dir_checkpoint / f'epoch_{epoch}.pth'))

# ============================================================
# ⭐⭐ 主程序 ⭐⭐
# ============================================================

if __name__ == '__main__':

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'使用设备: {device}')

    model = UNet(n_channels=1, n_classes=1, bilinear=False)
    model.to(device=device)

    train_model(model, device)
