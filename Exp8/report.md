# 实验八：Autoencoder 自编码器

202410315051-人工智能242-周落尘

## 一、实验目的

本次实验以 MNIST 手写数字数据集为对象，构建由编码器、解码器和分类头组成的联合模型，将自编码器的图像重建任务与有监督的数字分类任务结合。实验通过在训练阶段向输入加入高斯噪声、以干净图像作为重建目标，学习去噪自编码器的基本训练方法；同时利用共享的潜在向量完成十分类，加深对无监督表示学习、重构损失与交叉熵损失联合优化以及潜在特征压缩作用的理解。

## 二、实验内容

### 1. 导入必要库

- `os`：标准系统接口库，用于设置 `KMP_DUPLICATE_LIB_OK` 环境变量，避免 OpenMP 重复加载导致程序闪退。
- `torch`：PyTorch 核心库，提供张量运算、自动求导与 GPU 加速。
- `torch.nn as nn`：神经网络模块，用于搭建全连接编码器、解码器和分类头，并提供损失函数。
- `torch.optim as optim`：优化器模块，本实验使用 Adam 更新模型参数。
- `PIL.Image`：图像处理库核心类，提前导入以完成 Pillow 的 DLL 加载，避免随后导入 `torchvision` 时出现 `_imaging` 加载错误。
- `datasets`, `transforms`：视觉工具包，用于加载 MNIST 数据集并将图像转换为张量。
- `DataLoader`：数据加载工具，用于按批次打乱、迭代训练集和测试集。
- `matplotlib.pyplot as plt`：绘图库，用于绘制损失曲线、准确率曲线、混淆矩阵与重建效果图。
- `numpy as np`：科学计算库，用于构建混淆矩阵、统计类别准确率及设置刻度。
- `plt.rcParams`：绘图参数配置，设置微软雅黑、黑体等中文字体，并关闭负号显示异常。

```python
#%%
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决 OpenMP 重复加载导致闪退

import torch
import torch.nn as nn
import torch.optim as optim

# 先导入 PIL，规避 Pillow _imaging DLL 报错
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# 中文字体与负号显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
```

### 2. 设置超参数和运行设备

- `LATENT_DIM = 64`：设置潜在向量维度。编码器将 784 维图像压缩为 64 维，解码器和分类头均以该向量为输入。
- `USE_DENOISING = True`：开启去噪训练。每个批次先向输入加入高斯噪声，再送入模型，而重建目标仍为原始的干净图像。
- `NOISE_FACTOR = 0.2`：设置高斯噪声标准差为 0.2，加噪后通过 `torch.clamp` 将输入限制在 `[0, 1]` 范围内。
- `CLS_WEIGHT = 1.0`：设置分类损失权重 α，总损失为 `重建损失 + α × 分类损失`，本实验两者等权相加。
- `BATCH_SIZE = 256`：设置训练批次大小为 256；测试时使用 512 的批次大小以提高推理效率。
- `NUM_EPOCHS = 20`：设置训练轮数，整个训练集循环使用 20 次。
- `SAVE_MODEL = True`、`MODEL_PATH = "autoencoder_cls.pth"`：训练结束后将第 20 轮模型的全部参数保存到指定路径。
- `device`：优先使用可用的 NVIDIA GPU（CUDA），否则回退到 CPU；若使用 GPU，则同时打印显卡型号。

```python
#%%
# ===================== 扩展配置 =====================
LATENT_DIM = 64
USE_DENOISING = True
NOISE_FACTOR = 0.2
CLS_WEIGHT = 1.0          # 分类损失权重 alpha
BATCH_SIZE = 256
NUM_EPOCHS = 20
SAVE_MODEL = True
MODEL_PATH = "autoencoder_cls.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)
if device.type == "cuda":
    print("GPU型号:", torch.cuda.get_device_name(0))
```

输出：

```
使用设备: cuda
GPU型号: NVIDIA GeForce RTX 5060 Ti
```

### 3. 加载 MNIST 数据集

MNIST 的训练集包含 60000 张、测试集包含 10000 张 28×28 的手写数字灰度图。预处理仅使用 `transforms.ToTensor()`，将像素值由 `[0, 255]` 线性缩放到 `[0, 1]`，不进行额外的标准化，因此与解码器末端 `Sigmoid` 的输出范围以及加噪后截断到 `[0, 1]` 的操作保持一致。

训练集使用 `shuffle=True`，保证每轮以不同顺序遍历样本；测试集使用 `shuffle=False`，便于稳定评估和统计混淆矩阵。送入网络前，图像还会在训练与评估循环中通过 `view(images.size(0), -1)` 展平为 784 维向量。

```python
#%% 载入 MNIST 数据集
transform = transforms.Compose([transforms.ToTensor()])

train_dataset = datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
```

### 4. 定义自编码器与分类头

模型由三个子模块组成，整体参数量为 223002：

- **编码器 `encoder`**：`Linear(784, 128) → ReLU → Linear(128, 64) → ReLU`，将 784 维像素向量压缩为 64 维潜在向量，参数量为 108736。
- **解码器 `decoder`**：`Linear(64, 128) → ReLU → Linear(128, 784) → Sigmoid`，从潜在向量重建 784 维图像，输出值位于 `[0, 1]`，参数量为 109456。
- **分类头 `classifier`**：`Linear(64, 64) → ReLU → Linear(64, 10)`，直接以潜在向量为输入输出 10 类未归一化分数（logits），参数量为 4810。

模型提供 `encode`、`decode`、`classify` 三个方法。`forward` 先提取潜在向量 `z`，再分别解码得到 `recon`、分类得到 `logits`，最终同时返回重建图像和类别分数。训练目标由两部分组成：`nn.MSELoss()` 计算重建图像与干净输入之间的均方误差，`nn.CrossEntropyLoss()` 计算分类 logits 与真实标签之间的交叉熵；优化器采用学习率为 `1e-3` 的 Adam。

```python
#%% 定义自编码器 + 分类头
class Autoencoder(nn.Module):
    def __init__(self, latent_dim=64):
        super(Autoencoder, self).__init__()

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU()
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

        # 分类头（接在潜在向量后）
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def classify(self, z):
        return self.classifier(z)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        logits = self.classify(z)
        return recon, logits


#%% 实例化模型、损失函数和优化器
model = Autoencoder(latent_dim=LATENT_DIM).to(device)
recon_criterion = nn.MSELoss()
cls_criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
```

### 5. 训练及测试

- `total_loss_history`、`recon_loss_history`、`cls_loss_history`、`test_acc_history`：分别记录每轮的平均总损失、重建损失、分类损失和测试集准确率。
- 训练阶段：调用 `model.train()` 开启训练模式；将图像展平后加入标准差为 0.2 的高斯噪声，并截断到 `[0, 1]`，得到 `model_inputs`；模型同时输出重建图和分类 logits。
- 损失计算：重建损失以**未加噪的干净图像** `inputs` 为目标，分类损失以对应标签为目标，总损失为 `loss_recon + CLS_WEIGHT * loss_cls`，即 `loss_recon + loss_cls`。
- 参数更新：每批次依次执行 `optimizer.zero_grad()`、`loss_total.backward()` 和 `optimizer.step()`。
- 损失统计：每项的批损失乘以该批样本数后累加，轮末除以总样本数，得到按样本加权的真实平均值，避免最后不足 256 个样本的批次影响均值。
- 测试阶段：调用 `model.eval()` 并配合 `torch.no_grad()`，直接输入未加噪的测试图像，只使用分类输出计算准确率，不更新参数。
- 模型保存：全部轮次结束后，将第 20 轮模型的 `state_dict` 保存为 `autoencoder_cls.pth`。

```python
#%% 训练模型，记录 Loss / Acc
total_loss_history = []
recon_loss_history = []
cls_loss_history = []
test_acc_history = []

for epoch in range(NUM_EPOCHS):
    model.train()

    epoch_total_loss = 0.0
    epoch_recon_loss = 0.0
    epoch_cls_loss = 0.0
    total_samples = 0

    for images, labels in train_loader:
        inputs = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        # 去噪自编码器：输入加噪，重建目标仍是干净图
        if USE_DENOISING:
            model_inputs = torch.clamp(
                inputs + NOISE_FACTOR * torch.randn_like(inputs),
                0.0, 1.0
            )
        else:
            model_inputs = inputs

        recon, logits = model(model_inputs)

        loss_recon = recon_criterion(recon, inputs)
        loss_cls = cls_criterion(logits, labels)
        loss_total = loss_recon + CLS_WEIGHT * loss_cls

        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()

        bs = inputs.size(0)
        epoch_total_loss += loss_total.item() * bs
        epoch_recon_loss += loss_recon.item() * bs
        epoch_cls_loss += loss_cls.item() * bs
        total_samples += bs

    avg_total = epoch_total_loss / total_samples
    avg_recon = epoch_recon_loss / total_samples
    avg_cls = epoch_cls_loss / total_samples

    total_loss_history.append(avg_total)
    recon_loss_history.append(avg_recon)
    cls_loss_history.append(avg_cls)

    # 测试集评估准确率
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            inputs = images.view(images.size(0), -1).to(device)
            labels = labels.to(device)
            _, logits = model(inputs)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_acc = correct / total
    test_acc_history.append(test_acc)

    print(
        f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
        f"Total Loss: {avg_total:.4f} | "
        f"Recon Loss: {avg_recon:.4f} | "
        f"Cls Loss: {avg_cls:.4f} | "
        f"Test Acc: {test_acc:.4f}"
    )

if SAVE_MODEL:
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"模型已保存到: {MODEL_PATH}")
```

训练过程逐轮打印 `Total Loss`、`Recon Loss`、`Cls Loss` 和 `Test Acc`。本实验保存的结果文件未包含逐轮文本日志，四个历史列表对应的损失与准确率曲线见第 6 节；保存的最终模型权重为 `autoencoder_cls.pth`。

### 6. 可视化训练过程

训练结束后利用四个历史列表绘制三张图：

- **Loss 曲线**：在同一坐标系中绘制训练集的 `Total Loss`、`Recon Loss` 和 `Cls Loss`，分别使用圆形、方形和三角形标记，用于比较重建任务与分类任务的收敛过程及总损失的构成。
- **Accuracy 曲线**：用绿色曲线记录测试集准确率随 Epoch 的变化，反映模型对未见样本的分类泛化能力。
- **Loss 与 Acc 对比图**：采用双 y 轴，左轴红色曲线表示训练总损失，右轴绿色曲线表示测试准确率，用于观察“损失下降、准确率上升”的整体趋势。

```python
#%% 1) Loss 曲线
epochs = range(1, NUM_EPOCHS + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, total_loss_history, marker='o', label='Total Loss')
plt.plot(epochs, recon_loss_history, marker='s', label='Recon Loss')
plt.plot(epochs, cls_loss_history, marker='^', label='Cls Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curves')
plt.legend()
plt.grid(True)
plt.show()
```

输出：

<div align="center">
  <img width="800" height="500" alt="loss" src="https://github.com/user-attachments/assets/319eb916-9c23-47b3-ad6d-ca5eca2b7922" />
</div>

```python
#%% 2) Acc 曲线
plt.figure(figsize=(8, 5))
plt.plot(epochs, test_acc_history, marker='o', color='green', label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Curve')
plt.legend()
plt.grid(True)
plt.show()
```

输出：

<div align="center">
    <img width="800" height="500" alt="acc" src="https://github.com/user-attachments/assets/ca02ea82-be94-493f-872f-97c85266d1d6" />
</div>

```python
#%% 3) Loss 与 Acc 对比图（双 y 轴）
fig, ax1 = plt.subplots(figsize=(9, 5))

color1 = 'tab:red'
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Total Loss', color=color1)
ax1.plot(epochs, total_loss_history, marker='o', color=color1, label='Total Loss')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2 = ax1.twinx()
color2 = 'tab:green'
ax2.set_ylabel('Test Accuracy', color=color2)
ax2.plot(epochs, test_acc_history, marker='s', color=color2, label='Test Accuracy')
ax2.tick_params(axis='y', labelcolor=color2)

plt.title('Loss vs Accuracy Comparison')
fig.tight_layout()
plt.show()
```

输出：

<div align="center">
    <img width="900" height="500" alt="Loss Acc" src="https://github.com/user-attachments/assets/23057742-740f-4c51-94ab-6407f7030f76" />
</div>

### 7. 混淆矩阵与分类准确率

该段代码不依赖 `sklearn`，而是在测试集上手动统计 10×10 的混淆矩阵。矩阵的行表示真实类别、列表示预测类别，`conf_matrix[t, p]` 记录真实标签为 `t`、模型预测为 `p` 的样本数。遍历测试集时只取分类 logits，通过 `argmax(dim=1)` 得到预测类别，并在 `torch.no_grad()` 下完成全部推理。

随后使用 `plt.imshow` 以蓝色系绘制矩阵，通过颜色深浅和单元格数字同时展示样本数量；再按 `np.diag(conf_matrix) / conf_matrix.sum(axis=1)` 计算每一类的召回率（即该类样本中被正确识别的比例），最后输出总体测试准确率。

```python
#%% 4) 计算混淆矩阵（纯 PyTorch/NumPy，不依赖 sklearn）
model.eval()
num_classes = 10
conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

with torch.no_grad():
    for images, labels in test_loader:
        inputs = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        _, logits = model(inputs)
        preds = logits.argmax(dim=1)

        preds_np = preds.cpu().numpy()
        labels_np = labels.cpu().numpy()

        for t, p in zip(labels_np, preds_np):
            conf_matrix[t, p] += 1

# 绘制混淆矩阵
plt.figure(figsize=(8, 7))
plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix (MNIST Test Set)')
plt.colorbar()

tick_marks = np.arange(num_classes)
plt.xticks(tick_marks, range(num_classes))
plt.yticks(tick_marks, range(num_classes))

thresh = conf_matrix.max() / 2.0
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(
            j, i, format(conf_matrix[i, j], 'd'),
            ha="center", va="center",
            color="white" if conf_matrix[i, j] > thresh else "black"
        )

plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()

# 打印各类别准确率
class_acc = np.diag(conf_matrix) / conf_matrix.sum(axis=1)
for i in range(num_classes):
    print(f"类别 {i} 准确率: {class_acc[i]:.4f}")
print(f"总体测试准确率: {np.trace(conf_matrix) / np.sum(conf_matrix):.4f}")
```

输出：

<div align="center">
    <img width="800" height="700" alt="Confusion_Matrix" src="https://github.com/user-attachments/assets/73b3815a-d12c-44fc-a117-db973a37f514" />
</div>

```
类别 0 准确率: 0.9918
类别 1 准确率: 0.9912
类别 2 准确率: 0.9806
类别 3 准确率: 0.9861
类别 4 准确率: 0.9501
类别 5 准确率: 0.9709
类别 6 准确率: 0.9791
类别 7 准确率: 0.9796
类别 8 准确率: 0.9435
类别 9 准确率: 0.9613
总体测试准确率: 0.9738
```

### 8. 重建效果可视化

`visualize_reconstruction` 函数从测试集中取一个批次，选取前 5 张图像，将其展平后直接送入模型，只使用解码器的重建结果。图像按两行五列排列：上行为原始图像，下行为模型重建图像，并以灰度图形式显示，用于直观比较笔画、轮廓和背景的重建质量。

该函数在可视化前同样调用 `model.eval()` 并关闭梯度计算。与训练阶段不同，这里的输入没有额外加噪，因此该图直接展示的是模型在干净输入上的压缩—重建效果。

```python
#%% 可选：重建效果可视化
def visualize_reconstruction(model, images, rows=5):
    model.eval()
    images_flat = images.view(images.size(0), -1).to(device)

    with torch.no_grad():
        recon, _ = model(images_flat)

    images_cpu = images_flat.cpu().view(images.size(0), 28, 28).numpy()
    recon_cpu = recon.cpu().view(recon.size(0), 28, 28).numpy()

    plt.figure(figsize=(15, 5))
    for i in range(rows):
        plt.subplot(2, rows, i + 1)
        plt.imshow(images_cpu[i], cmap='gray')
        plt.axis('off')

        plt.subplot(2, rows, rows + i + 1)
        plt.imshow(recon_cpu[i], cmap='gray')
        plt.axis('off')

    plt.suptitle('Original vs Reconstruction')
    plt.show()


images, _ = next(iter(test_loader))
visualize_reconstruction(model, images, rows=5)
```

输出：

<div align="center">
    <img width="1500" height="500" alt="comparison" src="https://github.com/user-attachments/assets/882ec968-b08a-4bce-ad7b-b7ac486b85cb" />

</div>

> 注：结果文件名为 `comparison.png`，图中标题为 `Original vs Reconstruction`，内容是原始图像与自编码器重建图像的对比，并非不同模型之间的对比。

## 三、实验结果与分析

本实验的主线是共享潜在表示：模型结构决定它如何学习，训练过程反映它是否有效，分类与重建结果则展示这种共享带来的收益与取舍。

### 1. 模型结构与联合学习机制

模型共有 223002 个参数，其设计核心是共享潜在向量：编码器将 784 维图像压缩到 64 维，解码器据此重建图像，分类头据此判别类别，压缩比为 12.25∶1。总损失为 `L = L_MSE + αL_CE`，其中 `α = 1.0`；重建与分类共同约束编码器，使其既保留笔画信息，又形成可分的类别特征。训练时向输入加入标准差为 0.2 的噪声，而重建目标和分类标签保持干净，模型因而需要从扰动中恢复稳定结构，不能简单复制输入。解码器以 `Sigmoid` 约束输出范围，分类头则直接输出 logits 供交叉熵计算。

### 2. 训练损失与准确率分析

这种共享首先表现为训练中两类损失的同步下降。图中三条损失均为训练集的轮平均，准确率则为测试集准确率：总损失由第 1 轮约 0.75 降至第 2 轮约 0.34，最终约 0.07；其中分类损失从约 0.70 降至 0.05，是总损失的主要部分，重建损失则从约 0.07 缓降至 0.02。测试准确率随之由约 0.895 升至第 10 轮后的 0.97 附近，第 17 轮达到约 0.975，最终为 0.9738，说明重建辅助形成的特征确实改善了分类。

不过，损失下降并不等于训练没有波动。后期准确率的小幅起伏与未固定随机种子、随机噪声及固定学习率有关；保存的又是第 20 轮权重，而非表现最好的权重。因此，后续应划分验证集选优，并配合学习率调度和早停提升稳定性。

### 3. 混淆矩阵分析

训练所得表示的分类能力，最终由混淆矩阵具体呈现。10000 张测试图像的总体准确率为 97.38%，各类别均超过 94%，具体分布如下：

| 类别 | 该类样本数 | 正确识别数 | 类别准确率 |
|---:|---:|---:|---:|
| 0 | 980 | 972 | 99.18% |
| 1 | 1135 | 1125 | 99.12% |
| 2 | 1032 | 1012 | 98.06% |
| 3 | 1010 | 996 | 98.61% |
| 4 | 982 | 933 | 95.01% |
| 5 | 892 | 866 | 97.09% |
| 6 | 958 | 938 | 97.91% |
| 7 | 1028 | 1007 | 97.96% |
| 8 | 974 | 919 | 94.35% |
| 9 | 1009 | 970 | 96.13% |

共享表示对各类别的区分并不均衡：类别 0、1 的准确率最高，均超过 99%；类别 8、4 最低，分别为 94.35% 和 95.01%。类别 8 有 28 张误判为 3，类别 4 有 23 张误判为 9，类别 9 被预测为 7（14 张）、类别 5 被预测为 3（13 张）、类别 6 被预测为 0（10 张）也较常见。这些错误集中在轮廓或笔画拓扑相近的数字对，如 8 与 3、4 与 9、9 与 7、6 与 0；其余交叉项多为个位数，说明错误总体分散，模型并未系统性地混淆某两类。

### 4. 重建结果分析

分类之外，同一潜在向量还承担重建任务，联合学习的取舍在此体现得最直观。示例中的 7、2、1、0、4 均保留了正确的类别、笔画走向和位置，说明 64 维向量含有足够的形状信息；但重建边缘普遍变软，细笔画变粗或变浅，数字 4 与 0 的轮廓不如原图锐利。这是因为全连接网络未显式利用像素的二维邻域，而像素级 MSE 倾向于输出多种可能值的平均，从而牺牲高频细节。

此外，当前可视化使用的是干净输入，只验证了压缩—重建能力。要验证去噪效果，还需对测试输入额外加噪，将加噪输入、干净原图和重建图并列比较，并辅以 PSNR、SSIM 等指标。

## 四、实验心得与总结

本次实验让我理解了自编码器“编码—压缩—解码”的基本工作方式，以及如何将潜在向量同时用于重建和分类。通过把均方误差与交叉熵相加，模型既要从受噪声干扰的输入中恢复干净图像，又要利用同一潜在表示完成数字识别，体现了多任务联合学习对共享特征的约束作用。实验最终取得 97.38% 的测试准确率，重建结果也保留了数字的主要形状，说明 64 维潜在空间在压缩与分类之间取得了较好的平衡。

同时，实验结果也反映出一些可改进之处：重建图像边缘偏模糊，说明单纯使用全连接层和像素级均方误差难以保留精细结构，后续可尝试卷积自编码器、引入感知损失或采用变分自编码器；训练过程没有固定随机种子，且只保存最后一轮权重，后续可通过固定种子、划分验证集、保存最佳模型和加入学习率调度提高稳定性与可复现性。此外，本次去噪效果主要由训练方式保证，未来应补充含噪输入下的重建对比和定量指标，使去噪性能得到更直接的验证。
