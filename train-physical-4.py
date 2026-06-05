import logging
from pathlib import Path
import os
import csv

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

import numpy as np
from termcolor import colored
from tqdm import tqdm
import matplotlib.pyplot as plt

from unet import UNet
from utils.data_loading import SARWaveDataset

PARAMS = {
    "epochs": 500,
    "batch_size": 16,
    "learning_rate": 0.0002,
    "num_workers": 4,
}

train_x_dir = r"./dataset/train/X"
train_y_dir = r"./dataset/train/Y"
val_x_dir   = r"./dataset/val/X"
val_y_dir   = r"./dataset/val/Y"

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
# 损失函数（RMSE）
# ============================================================

class RMSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        return torch.sqrt(torch.mean((pred - gt) ** 2))

# ============================================================
# 验证集指标：全局 + 分区间 RMSE
# ============================================================

def evaluate_metrics(model, val_loader, device):
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for X, Y in val_loader:
            X = X.to(device)
            Y = Y.to(device)

            pred = model(X)

            pred = pred.squeeze(1).cpu().numpy()
            Y = Y.squeeze(1).cpu().numpy()

            preds.append(pred.reshape(-1))
            gts.append(Y.reshape(-1))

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
# 自动绘制 Loss / RMSE 曲线
# ============================================================

def plot_loss_curve(csv_path, fig_path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    epochs = data[:, 0]
    loss = data[:, 1]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss, label="Train Loss", color="blue")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

def plot_rmse_curve(csv_path, fig_path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    epochs = data[:, 0]
    rmse_all = data[:, 2]
    rmse_0_40 = data[:, 3]
    rmse_40_70 = data[:, 4]
    rmse_70_100 = data[:, 5]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, rmse_all, label="RMSE All", linewidth=2)
    plt.plot(epochs, rmse_0_40, label="RMSE 0–40m")
    plt.plot(epochs, rmse_40_70, label="RMSE 40–70m")
    plt.plot(epochs, rmse_70_100, label="RMSE 70–100m")

    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.title("Validation RMSE Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

# ============================================================
# 分区间特征重要性分析（遮挡法）
# ============================================================

def feature_importance(model, val_loader, device, fig_dir, log_dir, n_channels: int):
    model.eval()

    base_all, base_0_40, base_40_70, base_70_100 = evaluate_metrics(model, val_loader, device)

    importance = {
        "all": [],
        "0_40": [],
        "40_70": [],
        "70_100": []
    }

    for ch in range(n_channels):
        preds, gts = [], []

        with torch.no_grad():
            for X, Y in val_loader:
                X = X.to(device)
                Y = Y.to(device)

                X_masked = X.clone()
                X_masked[:, ch, :, :] = 0

                pred = model(X_masked)

                pred = pred.squeeze(1).cpu().numpy()
                Y = Y.squeeze(1).cpu().numpy()

                preds.append(pred.reshape(-1))
                gts.append(Y.reshape(-1))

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
    with open(log_dir / "feature_importance_by_interval.txt", "w", encoding="utf-8") as f:
        for ch in range(n_channels):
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
        plt.figure(figsize=(6, 4))
        plt.bar(range(n_channels), importance[interval])
        plt.xlabel("Channel Index")
        plt.ylabel("RMSE Increase")
        plt.title(f"Feature Importance ({interval})")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fig_dir / f"feature_importance_{interval}.png", dpi=300)
        plt.close()

# ============================================================
# ⭐⭐⭐ 训练函数（已加入均衡采样） ⭐⭐⭐
# ============================================================

def train_model(model, device, exp_dir, n_channels: int):

    epochs      = PARAMS["epochs"]
    batch_size  = PARAMS["batch_size"]
    lr          = PARAMS["learning_rate"]
    num_workers = PARAMS["num_workers"]

    criterion = RMSELoss()

    train_dataset = SARWaveDataset(train_x_dir, train_y_dir)
    val_dataset   = SARWaveDataset(val_x_dir, val_y_dir)

    # ============================================================
    # ⭐ 生成每个样本的区间标签（用于均衡采样）
    # ============================================================

    def get_interval_label(depth_map):
        d = depth_map.mean().item()
        if d < 40:
            return 0
        elif d < 70:
            return 1
        else:
            return 2

    interval_labels = []
    for i in range(len(train_dataset)):
        _, depth = train_dataset[i]
        interval_labels.append(get_interval_label(depth))

    interval_labels = torch.tensor(interval_labels)

    # 类别计数
    class_count = torch.bincount(interval_labels)
    class_weight = 1.0 / class_count.float()

    # 每个样本的权重
    sample_weights = class_weight[interval_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    # ============================================================
    # ⭐ 使用均衡采样的 DataLoader
    # ============================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader   = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)

    weight_dir = exp_dir / "weights"
    log_dir    = exp_dir / "logs"
    fig_dir    = exp_dir / "figs"

    writer = SummaryWriter(log_dir=str(log_dir / "tb"))

    scaler = torch.cuda.amp.GradScaler()

    # CSV 日志
    csv_path = log_dir / "train_log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["epoch", "train_loss", "rmse_all", "rmse_0_40", "rmse_40_70", "rmse_70_100"])

    best_rmse = {"overall": np.inf}
    best_epoch = {"overall": 0}

    print(colored("\n================== Training Start ==================\n", "cyan"))

    for epoch in range(1, epochs + 1):

        model.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=120, unit="batch")

        for X, Y in pbar:
            X = X.to(device)
            Y = Y.to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                pred = model(X)
                pred = pred.squeeze(1)
                Y = Y.squeeze(1)
                loss = criterion(pred, Y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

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
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow([epoch, epoch_loss, rmse_all, rmse_0_40, rmse_40_70, rmse_70_100])

        # YOLO 风格横向日志
        print(colored(
            f"Epoch {epoch:03d} | "
            f"Loss:{epoch_loss:.4f} | "
            f"RMSE-All:{rmse_all:.3f} | "
            f"0–40:{rmse_0_40:.3f} | "
            f"40–70:{rmse_40_70:.3f} | "
            f"70–100:{rmse_70_100:.3f}",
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

    # 分区间特征重要性分析
    feature_importance(model, val_loader, device, fig_dir, log_dir, n_channels)
    print(colored("Feature importance saved!", "green"))

    # 自动绘制 Loss / RMSE 曲线
    plot_loss_curve(csv_path, fig_dir / "loss_curve.png")
    plot_rmse_curve(csv_path, fig_dir / "rmse_curve.png")
    print(colored("Loss / RMSE 曲线已保存！", "green"))

# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    exp_dir = create_exp_folder("exp")
    logging.info(f"Experiment dir: {exp_dir}")

    # ⭐ 4 通道输入：VV + λ256 + λ192 + λ128
    n_channels = 4
    model = UNet(n_channels=n_channels, n_classes=1).to(device)

    train_model(model, device, exp_dir, n_channels)
