import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import r2_score

from unet import UNet
from utils.data_loading import SARWaveDataset

# ============================================================
# ⭐⭐ 统一参数设置 ⭐⭐
# ============================================================

PARAMS = {
    "epochs": 100,
    "batch_size": 4,
    "learning_rate": 1e-4,
    "loss": "smoothl1",     # l1 / smoothl1 / mse
    "num_workers": 4,
    "save_best_only": True,
}

# 数据路径
train_x_dir = r"./dataset/train/X"
train_y_dir = r"./dataset/train/Y"
val_x_dir   = r"./dataset/val/X"
val_y_dir   = r"./dataset/val/Y"

# ============================================================
# ⭐⭐ 自动创建 exp 文件夹 ⭐⭐
# ============================================================

def create_exp_folder(base="exp"):
    base = Path(base)
    base.mkdir(exist_ok=True)

    i = 1
    while (base / f"exp{i}").exists():
        i += 1

    exp_dir = base / f"exp{i}"
    exp_dir.mkdir()
    (exp_dir / "weights").mkdir()
    (exp_dir / "logs").mkdir()

    return exp_dir


# ============================================================
# ⭐⭐ 验证集指标计算 ⭐⭐
# ============================================================

def evaluate_metrics(model, val_loader, device):
    model.eval()
    preds = []
    gts = []

    with torch.no_grad():
        for X, Y in val_loader:
            X = X.to(device, dtype=torch.float32)
            Y = Y.to(device, dtype=torch.float32)

            pred = model(X)
            preds.append(pred.cpu().numpy().reshape(-1))
            gts.append(Y.cpu().numpy().reshape(-1))

    preds = np.concatenate(preds)
    gts = np.concatenate(gts)

    mae = np.mean(np.abs(preds - gts))
    rmse = np.sqrt(np.mean((preds - gts)**2))
    bias = np.mean(preds - gts)
    r2 = r2_score(gts, preds)

    return mae, rmse, bias, r2


# ============================================================
# ⭐⭐ 训练函数 ⭐⭐
# ============================================================

def train_model(model, device, exp_dir):

    epochs = PARAMS["epochs"]
    batch_size = PARAMS["batch_size"]
    learning_rate = PARAMS["learning_rate"]
    num_workers = PARAMS["num_workers"]

    # 损失函数
    if PARAMS["loss"].lower() == "l1":
        criterion = nn.L1Loss()
    elif PARAMS["loss"].lower() == "mse":
        criterion = nn.MSELoss()
    else:
        criterion = nn.SmoothL1Loss()

    # 数据集
    train_dataset = SARWaveDataset(train_x_dir, train_y_dir)
    val_dataset = SARWaveDataset(val_x_dir, val_y_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    logging.info(f"训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    best_val_loss = float('inf')

    weight_dir = exp_dir / "weights"

    # ============================================================
    # ⭐⭐ 训练循环 ⭐⭐
    # ============================================================
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0

        with tqdm(total=len(train_dataset), desc=f'Epoch {epoch}/{epochs}', unit='patch') as pbar:
            for X, Y in train_loader:

                X = X.to(device=device, dtype=torch.float32)
                Y = Y.to(device=device, dtype=torch.float32)

                pred = model(X)
                loss = criterion(pred, Y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                pbar.update(X.shape[0])
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

        logging.info(f"Epoch {epoch} Train Loss: {epoch_loss / len(train_dataset)}")

        # ---------------- 验证 ----------------
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, Y in val_loader:
                X = X.to(device=device, dtype=torch.float32)
                Y = Y.to(device=device, dtype=torch.float32)
                pred = model(X)
                val_loss += criterion(pred, Y).item()

        val_loss /= len(val_dataset)
        logging.info(f"验证集 Loss: {val_loss}")

        # ---------------- 保存模型 ----------------
        if PARAMS["save_best_only"]:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), str(weight_dir / 'best_model.pth'))
                logging.info("发现更优模型，已保存 best_model.pth")
        else:
            torch.save(model.state_dict(), str(weight_dir / f'epoch_{epoch}.pth'))


# ============================================================
# ⭐⭐ 主程序 ⭐⭐
# ============================================================

if __name__ == '__main__':

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'使用设备: {device}')

    # ⭐ 创建 exp 文件夹
    exp_dir = create_exp_folder("exp")
    log_dir = exp_dir / "logs"

    # ⭐ 保存训练配置
    with open(log_dir / "config.txt", "w") as f:
        for k, v in PARAMS.items():
            f.write(f"{k}: {v}\n")

    # ⭐ 输入通道数 = 4
    model = UNet(n_channels=6, n_classes=1, bilinear=False)
    model.to(device=device)

    # ⭐ 开始训练
    train_model(model, device, exp_dir)

    # ⭐ 训练完成后：加载最佳模型
    best_model_path = exp_dir / "weights" / "best_model.pth"
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        logging.info("已加载最佳模型，开始计算验证集精度指标")

        # ⭐ 重新构建验证集 DataLoader
        val_dataset = SARWaveDataset(val_x_dir, val_y_dir)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

        mae, rmse, bias, r2 = evaluate_metrics(model, val_loader, device)

        # ⭐ 输出到屏幕
        print("\n========== 最佳模型验证集指标 ==========")
        print(f"MAE  = {mae:.4f}")
        print(f"RMSE = {rmse:.4f}")
        print(f"Bias = {bias:.4f}")
        print(f"R²   = {r2:.4f}")

        # ⭐ 保存到 exp/logs
        with open(log_dir / "metrics.txt", "w") as f:
            f.write(f"MAE:  {mae:.4f}\n")
            f.write(f"RMSE: {rmse:.4f}\n")
            f.write(f"Bias: {bias:.4f}\n")
            f.write(f"R2:   {r2:.4f}\n")

        logging.info(f"最佳模型指标已保存到: {log_dir / 'metrics.txt'}")
