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

由于当前 ResNet-18 模型先使用预训练权重进行训练，而 ResNet-18 模型在官方数据集上预训练，其标准输入为 224×224 像素的三通道图像，因此为了匹配网络输入结构并充分利用预训练权重，通过 transforms.Compose 对原始 28×28 单通道的 FashionMNIST 图像进行预处理，将其转换为 224×224 的三通道数据格式，并加入 ImageNet 标准化。同时通过 build_loaders 函数固定随机种子抽取部分数据子集，并优化 DataLoader 的加载性能。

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

#### 通过对模型网络结构的输出观察可以看到，ResNet 保持了原始的特征提取层：

- 输入：3×224×224
- 第一层的特征提取层是（`Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d`）
    - `Conv2d`，卷积层：64 个卷积核，卷积后 3*224*224 -> 64*112*112
    - `BatchNorm2d`，归一层：将 64*112*112 进行归一化
    - `ReLU`，激活层：用 ReLU 激活函数激活
    - `MaxPool2d`，最大池化层：池化后 64*112*112 -> 64*56*56
- 然后有 8 个 `BasicBlock` 模块，这就是残差模块
- 每个残差模块有两层的卷积 + 归一 + 激活
- 然后每两个残差块后通道数会翻倍（64 -> 128 -> 256 -> 512），但同时特征图尺寸会减半（56*56 -> 28*28 -> 14*14 -> 7*7）
- 最后经过自适应平均池化 `AdaptiveAvgPool2d`，送入替换后的 Linear 全连接层，输出 10 类分类结果（总参数量约 1118 万）。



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

输出：

```

----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 64, 112, 112]           9,408
       BatchNorm2d-2         [-1, 64, 112, 112]             128
              ReLU-3         [-1, 64, 112, 112]               0
         MaxPool2d-4           [-1, 64, 56, 56]               0
            Conv2d-5           [-1, 64, 56, 56]          36,864
       BatchNorm2d-6           [-1, 64, 56, 56]             128
              ReLU-7           [-1, 64, 56, 56]               0
            Conv2d-8           [-1, 64, 56, 56]          36,864
       BatchNorm2d-9           [-1, 64, 56, 56]             128
             ReLU-10           [-1, 64, 56, 56]               0
       BasicBlock-11           [-1, 64, 56, 56]               0
           Conv2d-12           [-1, 64, 56, 56]          36,864
      BatchNorm2d-13           [-1, 64, 56, 56]             128
             ReLU-14           [-1, 64, 56, 56]               0
           Conv2d-15           [-1, 64, 56, 56]          36,864
      BatchNorm2d-16           [-1, 64, 56, 56]             128
             ReLU-17           [-1, 64, 56, 56]               0
       BasicBlock-18           [-1, 64, 56, 56]               0
           Conv2d-19          [-1, 128, 28, 28]          73,728
      BatchNorm2d-20          [-1, 128, 28, 28]             256
             ReLU-21          [-1, 128, 28, 28]               0
           Conv2d-22          [-1, 128, 28, 28]         147,456
      BatchNorm2d-23          [-1, 128, 28, 28]             256
           Conv2d-24          [-1, 128, 28, 28]           8,192
      BatchNorm2d-25          [-1, 128, 28, 28]             256
             ReLU-26          [-1, 128, 28, 28]               0
       BasicBlock-27          [-1, 128, 28, 28]               0
           Conv2d-28          [-1, 128, 28, 28]         147,456
      BatchNorm2d-29          [-1, 128, 28, 28]             256
             ReLU-30          [-1, 128, 28, 28]               0
           Conv2d-31          [-1, 128, 28, 28]         147,456
      BatchNorm2d-32          [-1, 128, 28, 28]             256
             ReLU-33          [-1, 128, 28, 28]               0
       BasicBlock-34          [-1, 128, 28, 28]               0
           Conv2d-35          [-1, 256, 14, 14]         294,912
      BatchNorm2d-36          [-1, 256, 14, 14]             512
             ReLU-37          [-1, 256, 14, 14]               0
           Conv2d-38          [-1, 256, 14, 14]         589,824
      BatchNorm2d-39          [-1, 256, 14, 14]             512
           Conv2d-40          [-1, 256, 14, 14]          32,768
      BatchNorm2d-41          [-1, 256, 14, 14]             512
             ReLU-42          [-1, 256, 14, 14]               0
       BasicBlock-43          [-1, 256, 14, 14]               0
           Conv2d-44          [-1, 256, 14, 14]         589,824
      BatchNorm2d-45          [-1, 256, 14, 14]             512
             ReLU-46          [-1, 256, 14, 14]               0
           Conv2d-47          [-1, 256, 14, 14]         589,824
      BatchNorm2d-48          [-1, 256, 14, 14]             512
             ReLU-49          [-1, 256, 14, 14]               0
       BasicBlock-50          [-1, 256, 14, 14]               0
           Conv2d-51            [-1, 512, 7, 7]       1,179,648
      BatchNorm2d-52            [-1, 512, 7, 7]           1,024
             ReLU-53            [-1, 512, 7, 7]               0
           Conv2d-54            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-55            [-1, 512, 7, 7]           1,024
           Conv2d-56            [-1, 512, 7, 7]         131,072
      BatchNorm2d-57            [-1, 512, 7, 7]           1,024
             ReLU-58            [-1, 512, 7, 7]               0
       BasicBlock-59            [-1, 512, 7, 7]               0
           Conv2d-60            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-61            [-1, 512, 7, 7]           1,024
             ReLU-62            [-1, 512, 7, 7]               0
           Conv2d-63            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-64            [-1, 512, 7, 7]           1,024
             ReLU-65            [-1, 512, 7, 7]               0
       BasicBlock-66            [-1, 512, 7, 7]               0
AdaptiveAvgPool2d-67            [-1, 512, 1, 1]               0
           Linear-68                   [-1, 10]           5,130
================================================================
Total params: 11,181,642
Trainable params: 11,181,642
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 62.79
Params size (MB): 42.65
Estimated Total Size (MB): 106.01

```

### 5. 训练及测试

- `evaluate(model, loader)`：模型评估函数。
    - `model.eval() + with torch.no_grad()`：切换评估模式并关闭梯度计算，仅做前向推理。
    - `total_loss += loss.item() * x.size(0)`：按 batch 样本数加权累加损失，最终除以总样本数得到真实平均损失。
    - `统计预测正确数 correct、总样本数 total`，并收集所有预测标签与真实标签，用于后续画混淆矩阵。
    - 返回 `avg_loss`, `acc`, `all_labels`, `all_preds`。
> `criterion = nn.CrossEntropyLoss()`：定义交叉熵损失函数，用于 10 分类任务。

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

```

- `train_and_eval(...)`：训练与测试主循环。
    - `history`：字典记录每轮的 `train_loss`、`test_loss`、`test_acc`。
    - 训练阶段：`model.train()`；`optimizer.zero_grad(set_to_none=True)` 清空梯度；前向计算、反向传播；`clip_grad_norm_(..., max_norm=5.0)` 梯度裁剪防止梯度爆炸；`optimizer.step()` 更新参数，并统计加权训练损失。
    - 评估与调度：每轮调用 `evaluate` 计算测试损失和准确率，写入 `history`；若存在 `scheduler` 则执行 `scheduler.step()`。
    - 最佳模型保存：若当前测试准确率超过 `best_acc`，深拷贝 `model.state_dict()` 到 CPU 保存为 `best_state`。
    - 日志与收尾：打印每轮 `Train Loss / Test Loss / Acc`；训练结束后加载最佳权重重新评估，打印 Best Test Acc，返回 `history`, `labels`, `preds`。
- `build_loaders(...)`：按主实验配置构建训练/测试 `DataLoader`。
- `train_and_eval(...)`：执行主实验，得到训练历史 `history` 以及最终模型的预测标签 `all_preds` 和真实标签 `all_labels`。

```python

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

输出：

```
Epoch [1/10] Train Loss: 0.4211 Test Loss: 0.2543 Acc: 0.9140
Epoch [2/10] Train Loss: 0.2277 Test Loss: 0.2467 Acc: 0.9045
Epoch [3/10] Train Loss: 0.1520 Test Loss: 0.2320 Acc: 0.9245
Epoch [4/10] Train Loss: 0.0940 Test Loss: 0.2496 Acc: 0.9210
Epoch [5/10] Train Loss: 0.0482 Test Loss: 0.2567 Acc: 0.9265
Epoch [6/10] Train Loss: 0.0178 Test Loss: 0.2457 Acc: 0.9350
Epoch [7/10] Train Loss: 0.0068 Test Loss: 0.2682 Acc: 0.9340
Epoch [8/10] Train Loss: 0.0035 Test Loss: 0.2768 Acc: 0.9360
Epoch [9/10] Train Loss: 0.0021 Test Loss: 0.2719 Acc: 0.9400
Epoch [10/10] Train Loss: 0.0016 Test Loss: 0.2684 Acc: 0.9370
Best Test Acc: 0.9400
```

### 6. 可视化训练结果

- 该段代码定义并调用 `plot_curves` 函数，根据训练记录的 `history`
- 绘制测试集损失值与准确率随 Epoch 变化的双子图曲线，添加网格与图例后以高分辨率保存至 res/resnet18_loss_acc.png，并在显示后关闭图窗以释放内存。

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

输出：

<div align="center">
  <img width="1000" height="400" alt="L A curve" src="https://github.com/user-attachments/assets/08be416e-3abc-448f-81e3-8b872af29e89" />
</div>

### 7. 混淆矩阵

- 该段代码定义并调用 `plot_confusion_matrix` 函数，基于真实标签与预测标签计算 10 类混淆矩阵，并用 Seaborn 热力图（蓝色系、显示数值标注）进行可视化，最后以高分辨率保存至 res/resnet18_confusion_matrix.png 并关闭图窗。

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

输出：

<div align="center">
  <img width="800" height="600" alt="mix" src="https://github.com/user-attachments/assets/8630e518-331c-4c71-b5be-e042967a877a" />
</div>

### 8. 迁移学习对比

- 该部分在相同的 1/10 数据子集和训练轮次下，分别对加载预训练权重（学习率 1e-4）与从零训练（学习率 1e-3）的 ResNet-18 进行训练和评估，保证对比公平。
- 最后将两者的测试损失与准确率曲线绘制在同一张对比图中保存，直观体现迁移学习收敛更快、初始精度更高且训练更稳定的优势。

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

输出：

```
有预训练权重：

Epoch [1/10] Train Loss: 0.5116 Test Loss: 0.3006 Acc: 0.8950
Epoch [2/10] Train Loss: 0.2712 Test Loss: 0.3206 Acc: 0.8850
Epoch [3/10] Train Loss: 0.1743 Test Loss: 0.2982 Acc: 0.9020
Epoch [4/10] Train Loss: 0.0921 Test Loss: 0.2528 Acc: 0.9210
Epoch [5/10] Train Loss: 0.0416 Test Loss: 0.2548 Acc: 0.9260
Epoch [6/10] Train Loss: 0.0170 Test Loss: 0.2438 Acc: 0.9340
Epoch [7/10] Train Loss: 0.0072 Test Loss: 0.2537 Acc: 0.9210
Epoch [8/10] Train Loss: 0.0046 Test Loss: 0.2514 Acc: 0.9290
Epoch [9/10] Train Loss: 0.0029 Test Loss: 0.2474 Acc: 0.9300
Epoch [10/10] Train Loss: 0.0030 Test Loss: 0.2507 Acc: 0.9290
Best Test Acc: 0.9340

无预训练权重：

Epoch [1/10] Train Loss: 0.8376 Test Loss: 0.7461 Acc: 0.7280
Epoch [2/10] Train Loss: 0.5641 Test Loss: 0.5176 Acc: 0.8090
Epoch [3/10] Train Loss: 0.4771 Test Loss: 0.5131 Acc: 0.8180
Epoch [4/10] Train Loss: 0.4083 Test Loss: 0.4338 Acc: 0.8460
Epoch [5/10] Train Loss: 0.3451 Test Loss: 0.3619 Acc: 0.8820
Epoch [6/10] Train Loss: 0.2912 Test Loss: 0.3755 Acc: 0.8700
Epoch [7/10] Train Loss: 0.2376 Test Loss: 0.3461 Acc: 0.8840
Epoch [8/10] Train Loss: 0.1819 Test Loss: 0.3370 Acc: 0.8850
Epoch [9/10] Train Loss: 0.1372 Test Loss: 0.3116 Acc: 0.8920
Epoch [10/10] Train Loss: 0.1079 Test Loss: 0.3183 Acc: 0.8920
Best Test Acc: 0.8920
```

<div align="center">
  <img width="1400" height="500" alt="T A L curve" src="https://github.com/user-attachments/assets/3dedf2d1-fd32-44fb-9d22-936fca6669e4" />
</div>

## 三、实验结果与分析

### 1. 通过summary打印模型网络结构：

- 输入：3×224×224
- 第一层的特征提取层是（Conv2d + BatchNorm2d + ReLU + MaxPool2d）
    - Conv2d，卷积层：64 个卷积核，卷积后 3*224*224 -> 64*112*112
    - BatchNorm2d，归一层：将 64*112*112 进行归一化
    - ReLU，激活层：用 ReLU 激活函数激活
    - MaxPool2d，最大池化层：池化后 64*112*112 -> 64*56*56
- 然后有 8 个 BasicBlock 模块，这就是残差模块
- 每个残差模块有两层的卷积 + 归一 + 激活

> 虽然在模型结构打印结果中未显示显式的跳跃连接，但 ResNet 的残差结构实际封装在 BasicBlock 模块内。在每个残差块中，输入特征一方面经过两层卷积构成残差映射。

> 另一方面通过恒等映射或 1×1 卷积进行快捷连接，并在块内进行逐元素相加，从而实现残差学习机制。正是由于残差连接能够有效缓解深层网络中的梯度消失和性能退化问题，ResNet 才能够采用逐阶段降低特征图空间分辨率、同时增加通道数的设计方式，使网络在保持训练稳定性的同时逐步提取更高层次的语义特征。

> 这就是每两个残差块后通道数会翻倍（64 -> 128 -> 256 -> 512），但同时特征图尺寸会减半（56*56 -> 28*28 -> 14*14 -> 7*7）的原因。

最后经过 AdaptiveAvgPool2d 自适应平均池化，线性分类层为对应 10 分类输出设置为 10 输出格式（总参数量约 11,181,642）。

### 2. 通过预训练模型的训练日志与可视化结果：

- 整体来看，该预训练模型收敛速度快、最终性能表现良好，前 5 个 Epoch 完成主要性能提升，后期轻微波动属正常现象，因为实验随机选择部分数据（主实验为 20%，对比实验为 10%）进行训练和测试，不会完美地学习所有数据。
- 预处理阶段将输入调整为 224×224 三通道并加入 ImageNet 标准化，配合 AdamW、余弦退火学习率和梯度裁剪，使训练更稳定。测试损失前期快速下降体现模型高效学习，后期波动则可能是轻微过拟合或数据抽样波动所致；测试准确率前期快速收敛、后期稳定，且自动保存最佳权重，说明模型泛化能力较好。

### 3. 通过混淆矩阵：

- 矩阵对角线上的正确分类数值普遍较高，说明多数类别分类精度较高。
- 不过模型存在明显的易错类别：如 T 恤（0）和衬衫（6）等外观款式相近的类别常被误分，存在少量跨类别误分，但数量有限。整体来看，模型对多数类别分类效果达标。

### 4. 通过迁移学习和非迁移学习的训练日志与可视化结果：
  
- 在少量数据（1/10）和较少训练轮次（10 Epoch）的条件下，使用预训练权重的模型（学习率 1e-4）收敛速度明显更快，第 1 个 Epoch 准确率已达 0.8950、损失为 0.3006，最终最佳测试准确率达到 0.9340。
- 无预训练模型（学习率 1e-3）由于从零开始训练，第 1 个 Epoch 准确率仅 0.7280、损失为 0.7461，整个收敛过程相对缓慢且前期波动较大，最终最佳测试准确率为 0.8920，需要更大的学习率或更多的训练迭代次数。
- 这一现象说明的点和上课时的内容相吻合，迁移学习可以利用预训练模型在大规模数据上学习到的通用特征，使模型在小数据场景下仍能快速达到较好的性能。

## 四、实验心得与总结

本次实验加深了我对ResNet残差结构和迁移学习的理解。ResNet通过BasicBlock与跳跃连接有效缓解深层网络梯度消失问题；预训练模型在小样本下收敛更快，准确率明显高于从零训练。同时掌握了混淆矩阵分析与GPU环境配置，提升了深度学习实践能力。
