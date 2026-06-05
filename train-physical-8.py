import logging
from pathlib import Path
import os
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from termcolor import colored
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import csv

from unet import UNet
from utils.data_loading import SARWaveDataset   # ⭐ Dataset 不需要改

# ============================================================
# 全局参数
# ============================================================

PARAMS = {
    "epochs": 100,
    "batch_size": 4,
    "learning_rate": 1e-4,
    "num_workers": 4,
}

train_x_dir = r"./dataset/train/X"
train_y_dir = r"./dataset/train/Y"
val_x_dir   = r"./dataset/val/X"
val_y_dir   = r"./dataset/val/Y"

# ============================================================
# 自动创建 exp 文件夹
# ============================================================

def create_exp_folder(base="exp"):
    base = Path(base)
    base.mkdir(exist_ok=True)

    i = 1
    while (base / f"exp{i}").exists():
        i += 1

    exp_dir = base / f"exp{i}"
    (exp_dir / "weights").mkdir(parents=True, exist_ok=True)
    (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
    (exp_dir / "figs").mkdir(parents=True, exist_ok=True)

    return exp_dir


# ============================================================
# 损失函数（无物理约束）
# ============================================================

class RMSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        return torch.sqrt(torch.mean((pred - gt) ** 2))


# ============================================================
# 验证集指标
# ============================================================

def evaluate_metrics(model, val_loader, device):
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for X, Y in val_loader:
            X = X.to(device)
            Y = Y.to(device)

            pred = model(X)
            preds.append(pred.cpu().numpy().reshape(-1))
            gts.append(Y.cpu().numpy().reshape(-1))

    preds = np.concatenate(preds)
    gts = np.concatenate(gts)

    rmse_all = np.sqrt(np.mean((preds - gts) ** 2))

    def seg_rmse(lo, hi):
        mask = (gts >= lo) & (gts < hi)
        if mask.sum() == 0:
            return np.nan
        return np.sqrt(np.mean((preds[mask] - gts[mask]) ** 2))

    return (
        rmse_all,
        seg_rmse(0, 40),
        seg_rmse(40, 70),
        seg_rmse(70, 100)
    )


# ============================================================
# 分区间特征重要性分析（遮挡法）
# ============================================================

def feature_importance(model, val_loader, device, fig_dir, log_dir):
    model.eval()

    base_all, base_0_40, base_40_70, base_70_100 = evaluate_metrics(model, val_loader, device)

    importance = {
        "all": [],
        "0_40": [],
        "40_70": [],
        "70_100": []
    }

    for ch in range(8):  # ⭐ 8 通道输入
        preds, gts = [], []

        with torch.no_grad():
            for X, Y in val_loader:
                X = X.to(device)
                Y = Y.to(device)

                X_masked = X.clone()
                X_masked[:, ch, :, :] = 0

                pred = model(X_masked)
                preds.append(pred.cpu().numpy().reshape(-1))
                gts.append(Y.cpu().numpy().reshape(-1))

        preds = np.concatenate(preds)
        gts = np.concatenate(gts)

        rmse_all = np.sqrt(np.mean((preds - gts) ** 2))

        def seg_rmse(lo, hi):
            mask = (gts >= lo) & (gts < hi)
            if mask.sum() == 0:
                return np.nan
            return np.sqrt(np.mean((preds[mask] - gts[mask]) ** 2))

        rmse_0_40 = seg_rmse(0, 40)
        rmse_40_70 = seg_rmse(40, 70)
        rmse_70_100 = seg_rmse(70, 100)

        importance["all"].append(rmse_all - base_all)
        importance["0_40"].append(rmse_0_40 - base_0_40)
        importance["40_70"].append(rmse_40_70 - base_40_70)
        importance["70_100"].append(rmse_70_100 - base_70_100)

    # 保存 txt
    with open(log_dir / "feature_importance_by_interval.txt", "w") as f:
        for ch in range(8):
            f.write(
                f"Channel {ch}: "
                f"All={importance['all'][ch]:.4f}, "
                f"0-40={importance['0_40'][ch]:.4f}, "
                f"40-70={importance['40_70'][ch]:.4f}, "
                f"70-100={importance['70_100'][ch]:.4f}\n"
            )

    # 保存图
    intervals = ["all", "0_40", "40_70", "70_100"]
    for interval in intervals:
        plt.figure(figsize=(8, 4))
        plt.bar(range(8), importance[interval])
        plt.xlabel("Channel Index")
        plt.ylabel("RMSE Increase")
        plt.title(f"Feature Importance ({interval})")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_dir / f"feature_importance_{interval}.png", dpi=300)
        plt.close()


# ============================================================
# 训练函数
# ============================================================

def train_model(model, device, exp_dir):

    epochs      = PARAMS["epochs"]
    batch_size  = PARAMS["batch_size"]
    lr          = PARAMS["learning_rate"]
    num_workers = PARAMS["num_workers"]

    criterion = RMSELoss()

    train_dataset = SARWaveDataset(train_x_dir, train_y_dir)
    val_dataset   = SARWaveDataset(val_x_dir, val_y_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)

    weight_dir = exp_dir / "weights"
    log_dir    = exp_dir / "logs"
    fig_dir    = exp_dir / "figs"

    writer = SummaryWriter(log_dir=str(log_dir / "tb"))

    # CSV 日志
    csv_path = log_dir / "train_log.csv"
    with open(csv_path, "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["epoch", "train_loss", "rmse_all", "rmse_0_40", "rmse_40_70", "rmse_70_100"])

    best_rmse = {"overall": np.inf}
    best_epoch = {"overall": 0}

    print(colored("\n================== Training Start ==================\n", "cyan"))

    for epoch in range(1, epochs + 1):

        model.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100, unit="batch")

        for X, Y in pbar:
            X = X.to(device)
            Y = Y.to(device)

            pred = model(X)
            loss = criterion(pred, Y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss /= len(train_loader)

        # 验证
        rmse_all, rmse_0_40, rmse_40_70, rmse_70_100 = evaluate_metrics(model, val_loader, device)

        # TensorBoard
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("RMSE/all", rmse_all, epoch)
        if not np.isnan(rmse_0_40):
            writer.add_scalar("RMSE/0_40", rmse_0_40, epoch)
        if not np.isnan(rmse_40_70):
            writer.add_scalar("RMSE/40_70", rmse_40_70, epoch)
        if not np.isnan(rmse_70_100):
            writer.add_scalar("RMSE/70_100", rmse_70_100, epoch)

        # CSV 记录
        with open(csv_path, "a", newline="") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow([epoch, epoch_loss, rmse_all, rmse_0_40, rmse_40_70, rmse_70_100])

        print(colored(
            f"Epoch {epoch:03d} | Loss: {epoch_loss:.4f} | "
            f"RMSE → All:{rmse_all:.3f} | 0–40:{rmse_0_40:.3f} | 40–70:{rmse_40_70:.3f} | 70–100:{rmse_70_100:.3f}",
            "yellow"
        ))

        # 保存最优模型
        if rmse_all < best_rmse["overall"]:
            best_rmse["overall"] = rmse_all
            best_epoch["overall"] = epoch
            torch.save(model.state_dict(), weight_dir / "best_overall.pth")

    writer.close()

    print(colored("\n================== Training Finished ==================\n", "cyan"))
    print("Best epoch:", best_epoch)

    # ⭐ 分区间特征重要性分析
    feature_importance(model, val_loader, device, fig_dir, log_dir)
    print(colored("Feature importance saved!", "green"))


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    exp_dir = create_exp_folder("exp")
    logging.info(f"Experiment dir: {exp_dir}")

    # ⭐ 8 通道输入（含梯度）
    model = UNet(n_channels=8, n_classes=1).to(device)

    train_model(model, device, exp_dir)
