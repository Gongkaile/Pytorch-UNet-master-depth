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

# ============================================================
# 全局参数
# ============================================================

PARAMS = {
    "epochs": 200,
    "batch_size": 16,
    "learning_rate": 1e-4,
    "num_workers": 4,
    "warmup_epochs": 5,
    "max_grad_norm": 1.0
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
# ⭐ 复合损失函数（RMSE + 相对误差）
# ============================================================

class CompositeLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, gt):
        # RMSE
        rmse = torch.sqrt(torch.mean((pred - gt) ** 2))

        # ⭐ 防止浅水区除零爆炸
        safe_gt = torch.clamp(gt, min=5.0)

        # 相对误差
        rel = (pred - gt) / safe_gt
        rel_rmse = torch.sqrt(torch.mean(rel ** 2))

        return self.alpha * rmse + self.beta * rel_rmse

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
# WeightedRandomSampler（训练阶段均衡采样）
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

def build_weighted_sampler(train_y_dir):
    labels = {}
    for fname in os.listdir(train_y_dir):
        if fname.endswith(".npy"):
            idx = int(fname.split("_")[1].split(".")[0])
            depth = np.load(os.path.join(train_y_dir, fname))
            depth_mean = float(depth.mean())

            if depth_mean < 40:
                lab = 0
            elif depth_mean < 70:
                lab = 1
            elif depth_mean < 100:
                lab = 2
            else:
                lab = 3

            labels[idx] = lab

    counts = {}
    for lab in labels.values():
        counts[lab] = counts.get(lab, 0) + 1

    class_weights = {lab: 1.0 / cnt for lab, cnt in counts.items()}
    sample_weights = [class_weights[labels[i]] for i in sorted(labels.keys())]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

# ============================================================
# Warmup + Cosine 学习率
# ============================================================

def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]

def warmup_lr(epoch, warmup_epochs, base_lr):
    return base_lr * (epoch / warmup_epochs)

# ============================================================
# ⭐ 训练函数（AMP + Warmup + Cosine + 均衡采样 + 梯度裁剪 + 复合损失）
# ============================================================

def train_model(model, device, exp_dir, n_channels: int):

    epochs      = PARAMS["epochs"]
    batch_size  = PARAMS["batch_size"]
    lr          = PARAMS["learning_rate"]
    num_workers = PARAMS["num_workers"]
    warmup_epochs = PARAMS["warmup_epochs"]
    max_grad_norm = PARAMS["max_grad_norm"]

    criterion = CompositeLoss(alpha=1.0, beta=0.3)

    train_dataset = SARWaveDataset(train_x_dir, train_y_dir)
    val_dataset   = SARWaveDataset(val_x_dir, val_y_dir)

    sampler = build_weighted_sampler(train_y_dir)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    optimizer = optim.Adam(model.parameters(), lr=lr)

    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)

    weight_dir = exp_dir / "weights"
    log_dir    = exp_dir / "logs"
    fig_dir    = exp_dir / "figs"

    writer = SummaryWriter(log_dir=str(log_dir / "tb"))

    scaler = torch.cuda.amp.GradScaler()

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

        # ⭐ Warmup 学习率
        if epoch <= warmup_epochs:
            warm_lr = warmup_lr(epoch, warmup_epochs, lr)
            for param_group in optimizer.param_groups:
                param_group["lr"] = warm_lr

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

            # ⭐ 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss /= len(train_loader)

        # ⭐ Warmup 结束后使用 Cosine 调度
        if epoch > warmup_epochs:
            scheduler.step(epoch)

        writer.add_scalar("LR", get_lr(optimizer), epoch)

        rmse_all, rmse_0_40, rmse_40_70, rmse_70_100 = evaluate_metrics(model, val_loader, device)

        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("RMSE/all", rmse_all, epoch)

        if not np.isnan(rmse_0_40):
            writer.add_scalar("RMSE/0_40", rmse_0_40, epoch)
        if not np.isnan(rmse_40_70):
            writer.add_scalar("RMSE/40_70", rmse_40_70, epoch)
        if not np.isnan(rmse_70_100):
            writer.add_scalar("RMSE/70_100", rmse_70_100, epoch)

        with open(csv_path, "a", newline="") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow([epoch, epoch_loss, rmse_all, rmse_0_40, rmse_40_70, rmse_70_100])

        print(colored(
            f"Epoch {epoch:03d} | "
            f"Loss:{epoch_loss:.4f} | "
            f"RMSE-All:{rmse_all:.3f} | "
            f"0–40:{rmse_0_40:.3f} | "
            f"40–70:{rmse_40_70:.3f} | "
            f"70–100:{rmse_70_100:.3f}",
            "yellow"
        ))

        if rmse_all < best_rmse["overall"]:
            best_rmse["overall"] = rmse_all
            best_epoch["overall"] = epoch
            torch.save(model.state_dict(), weight_dir / "best_overall.pth")

    writer.close()

    print(colored("\n================== Training Finished ==================\n", "cyan"))
    print("Best epoch:", best_epoch)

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

    n_channels = 4
    model = UNet(n_channels=n_channels, n_classes=1).to(device)

    train_model(model, device, exp_dir, n_channels)
