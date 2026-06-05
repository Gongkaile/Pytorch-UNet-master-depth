import os
import numpy as np
import torch
from torch.utils.data import Dataset

class SARWaveDataset(Dataset):
    def __init__(self, x_dir, y_dir):
        self.x_dir = x_dir
        self.y_dir = y_dir
        self.x_files = sorted(os.listdir(x_dir))
        self.y_files = sorted(os.listdir(y_dir))

        assert len(self.x_files) == len(self.y_files), "X 和 Y 数量不一致"

    def __len__(self):
        return len(self.x_files)

    def __getitem__(self, idx):
        # 读取 X（多通道）
        X = np.load(os.path.join(self.x_dir, self.x_files[idx]))   # (10,256,256)
        X = torch.tensor(X, dtype=torch.float32)                   # 不要加维度！！！

        # 读取 Y（单通道）
        Y = np.load(os.path.join(self.y_dir, self.y_files[idx]))   # (256,256)
        Y = torch.tensor(Y, dtype=torch.float32).unsqueeze(0)      # → (1,256,256)

        return X, Y
