# 实验七：ResNet 残差网络

202410315051-人工智能242-周落尘

## 一、实验目的

本次实验基于ResNet-18官方网络架构及其预训练权重，以MNIST数据集为分类任务构建分类模型。实验通过加载预训练的ResNet-18模型，旨在加深对残差网络结构特点及迁移学习基本原理的理解。

## 二、实验内容

### 1. 导入必要库

- `os`：标准系统接口库，用于路径拼接、创建输出目录及环境变量管理。
- `random`：Python内置随机数库，用于固定原生随机种子。
- `Path`：面向对象路径管理工具，用于规范化保存结果的文件路径。
- `numpy as np`：科学计算库，辅助数组处理与生成随机采样索引。
- `torch`：PyTorch核心库，提供张量运算与GPU加速。
- `torch.nn as nn`：神经网络模块，提供全连接层等网络基础组件。
- `torch.optim as optim`：优化器模块，提供Adam、AdamW等算法更新参数。
- `torch.nn.functional as F`：函数式接口，提供激活与交叉熵损失计算。
- `Data Loader, Subset`：数据加载与子集工具，用于批量迭代并随机截取部分样本加速训练。
- `PIL.Image`：图像处理库核心类，提前导入以预加载DLL，避免Windows下torchvision出现DLL加载错误。
- `datasets`, `transforms`, `models`：视觉工具包，用于加载数据集、图像预处理并导入官方预训练模型。
- `matplotlib.pyplot as plt`：绘图库，用于可视化损失与准确率训练曲线。
- `torchsummary.summary`：模型结构打印工具，直观展示网络层参数与特征图维度。
- `sklearn.metrics.confusion_matrix`：评估工具，用于计算分类任务的混淆矩阵。
- `seaborn as sns`：高级可视化库，用于以热力图形式展示混淆矩阵。
- `set_seed(seed=42)`：随机种子固定函数，统一固定random、numpy、torch（CPU/GPU）的随机数种子，保证实验可复现。
- `torch.backends.cudnn.deterministic / benchmark`：CuDNN确定性配置，开启确定性模式并关闭自动寻优，确保每次运行结果一致。

```python

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

# 关键：提前导入 PIL，确保其DLL加载完成
from PIL import Image

from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

```

### 2. 设置超参数和设备

- `SEED = 42`：设置全局随机种子。固定数据随机抽样与参数初始化，保证每次运行结果可复现。
- `BATCH_SIZE = 16`：设置批次大小。ResNet-18 输入图片被放大到了 224×224，把 batch_size 设小一点防止显存或内存过载。
- `EPOCHS = 10`：设置训练轮数，整个数据集循环训练 10 次。
- `DATA_RATIO = 5`：设置数据抽样比例。主实验只随机抽取 1/5 的数据集，减小训练成本。
- `LR_PRETRAIN = 1e-4`：设置预训练模型学习率。加载预训练权重后用较小学习率微调，避免破坏已学到的特征。
- `LR_SCRATCH = 1e-3`：设置无预训练模型学习率。从零开始训练时用较大学习率加快收敛。
- `WEIGHT_DECAY = 1e-4`：设置权重衰减系数，配合优化器做正则化，抑制过拟合。
- `OUT_DIR = Path("res")`：设置结果输出目录，统一保存训练曲线和混淆矩阵图片，不存在则自动创建。
- `DEVICE = ...`：智能选择计算设备。优先检测电脑有可用的 N 卡（CUDA），其次兼容苹果 MPS，都没有则回退到 CPU 跑。
- `print(...)`：打印选择的设备。

```python

SEED = 42
BATCH_SIZE = 16
EPOCHS = 10
DATA_RATIO = 5          # 主实验使用 1/5 数据
LR_PRETRAIN = 1e-4      # 预训练模型学习率
LR_SCRATCH = 1e-3       # 从零训练学习率
WEIGHT_DECAY = 1e-4

OUT_DIR = Path("res")
OUT_DIR.mkdir(exist_ok=True)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Device:", DEVICE)

```

输出：

```
Device: cuda
```

### 3. 加载数据

```python

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


def build_loaders(n_subset=5, seed=SEED, batch_size=BATCH_SIZE):
    train_full = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_full = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=transform
    )

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(
        len(train_full), len(train_full) // n_subset, replace=False
    ).tolist()
    test_idx = rng.choice(
        len(test_full), len(test_full) // n_subset, replace=False
    ).tolist()

    train_dataset = Subset(train_full, train_idx)
    test_dataset = Subset(test_full, test_idx)

    num_workers = 2 if os.name != "nt" else 0
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(num_workers > 0)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        persistent_workers=(num_workers > 0)
    )

    return train_loader, test_loader, train_dataset, test_dataset

```

### 4. 导入官方模型

```python

def build_model(use_pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(DEVICE)


model = build_model(use_pretrained=True)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR_PRETRAIN,
    weight_decay=WEIGHT_DECAY
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)

summary(model, input_size=(3, 224, 224), device=str(DEVICE))

```

### 5. 训练及测试

```python

criterion = nn.CrossEntropyLoss()


def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)

            total_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc, np.array(all_labels), np.array(all_preds)


def train_and_eval(model, optimizer, scheduler,
                   train_loader, test_loader, epochs=EPOCHS):
    history = {
        "train_loss": [],
        "test_loss": [],
        "test_acc": []
    }

    best_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            seen += x.size(0)

        train_loss = running_loss / seen
        test_loss, test_acc, labels, preds = evaluate(model, test_loader)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if scheduler is not None:
            scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        test_loss, test_acc, labels, preds = evaluate(model, test_loader)
        print(f"Best Test Acc: {test_acc:.4f}")

    return history, labels, preds


train_loader, test_loader, train_dataset, test_dataset = build_loaders(
    n_subset=DATA_RATIO, seed=SEED, batch_size=BATCH_SIZE
)

history, all_labels, all_preds = train_and_eval(
    model, optimizer, scheduler,
    train_loader, test_loader,
    epochs=EPOCHS
)

```

### 6. 可视化训练结果

```python

def plot_curves(history, save_path=OUT_DIR / "resnet18_loss_acc.png"):
    epochs = range(1, len(history["test_loss"]) + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["test_loss"], marker="o", label="Test Loss")
    plt.title("Test Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["test_acc"], marker="o", label="Test Accuracy")
    plt.title("Test Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


plot_curves(history)

```

### 7. 混淆矩阵

```python

class_names = [str(i) for i in range(10)]


def plot_confusion_matrix(
    y_true, y_pred,
    save_path=OUT_DIR / "resnet18_confusion_matrix.png"
):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


plot_confusion_matrix(all_labels, all_preds)

```

### 8. 迁移学习对比

```python

def train_model(use_pretrained, train_loader, test_loader, epochs=EPOCHS):
    set_seed(SEED)

    model = build_model(use_pretrained=use_pretrained)
    lr = LR_PRETRAIN if use_pretrained else LR_SCRATCH

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    history, labels, preds = train_and_eval(
        model, optimizer, scheduler,
        train_loader, test_loader,
        epochs=epochs
    )

    return model, history, labels, preds


def plot_comparison(
    hist_pre, hist_scr,
    save_path=OUT_DIR / "resnet18_loss_acc_comparison.png"
):
    epochs = range(1, len(hist_pre["test_loss"]) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(
        epochs, hist_pre["test_loss"],
        "o-", label="With Pretrained Weights", color="red"
    )
    plt.plot(
        epochs, hist_scr["test_loss"],
        "s-", label="Without Pretrained Weights", color="green"
    )
    plt.title("Test Loss Curve Comparison", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(
        epochs, hist_pre["test_acc"],
        "o-", label="With Pretrained Weights", color="red"
    )
    plt.plot(
        epochs, hist_scr["test_acc"],
        "s-", label="Without Pretrained Weights", color="green"
    )
    plt.title("Test Accuracy Curve Comparison", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# 迁移对比实验：参考文档使用 1/10 数据
train_loader_cmp, test_loader_cmp, _, _ = build_loaders(
    n_subset=10, seed=SEED, batch_size=BATCH_SIZE
)

model_pre, hist_pre, labels_pre, preds_pre = train_model(
    use_pretrained=True,
    train_loader=train_loader_cmp,
    test_loader=test_loader_cmp,
    epochs=EPOCHS
)

model_scr, hist_scr, labels_scr, preds_scr = train_model(
    use_pretrained=False,
    train_loader=train_loader_cmp,
    test_loader=test_loader_cmp,
    epochs=EPOCHS
)

plot_comparison(hist_pre, hist_scr)

```

## 三、实验结果与分析

## 四、实验心得与总结
