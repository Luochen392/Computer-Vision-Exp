# 实验六：Inception 网络

202410315051-人工智能242-周落尘

## 一、实验目的


## 二、实验内容
### 1. 导入必要库及环境配置

- `torch`：PyTorch核心库，提供张量运算与GPU加速。
- `torch.nn as nn`：神经网络模块，提供全连接等网络基础组件。
- `torch.nn.functional as F`：函数式接口，提供激活与交叉熵损失计算。
- `torch.optim as optim`：优化器模块，提供 Adam 等算法更新参数。
- `datasets, transforms, models`：视觉工具包，用于预处理并加载预训练模型。
- `Subset`：数据子集提取工具，用于随机截取部分样本加速训练。
- `matplotlib.pyplot`：绘图库，用于可视化对比训练曲线。
- `numpy as np`：科学计算库，辅助数组处理与生成随机索引。
- `torchsummary`：模型结构打印工具，直观展示网络层参数与维度。

> 解决中文显示问题：
> - plt.rcParams['font.sans-serif']：指定全局字体为黑体，解决图表中文乱码。
> - plt.rcParams['axes.unicode_minus']：确保坐标轴负号正常显示，避免变方块。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
import numpy as np
import matplotlib.pyplot as plt
from torchsummary import summary

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
```

### 2. 配置超参数和设备

- `batch_size = 16`：设置批次大小。Inception-v3 模型巨大且输入图片被放大到了 299x299，把 batch_size 设小一点防止电脑内存过载。
- `device = ...`：智能选择计算设备。检测电脑有可用的 N 卡（CUDA），就用 GPU 跑。
- `print(...)`：打印选择的设备。

```python
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"当前使用的设备: {device}")
```

输出：
```
当前使用的设备: cpu
```

### 3. 数据准备
- #### i.定义图像预处理流程
  使用 transforms.Compose 构建预处理流水线：将原始的 28×28 单通道图像放大至 299×299，转为 3 通道，并转换为 PyTorch 张量，以适配 Inception-v3 模型的输入要求。

```python
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)
```

- #### ii.加载数据集并抽取子集
  下载并加载 Fashion-MNIST 训练集与测试集。为了在 CPU 上加快运行速度，代码利用固定随机种子生成索引，从完整数据集中仅随机抽取了 1%（n=100）的样本构建子集。

```python
# 截取部分数据（n=100表示取1%的数据）
n = 100 
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)// n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)// n, replace=False)
```

- #### iii.构建数据加载器
  利用 Subset 截取对应的子集数据，并通过 DataLoader 将其封装为分批次的迭代器（train_loader 和 test_loader），同时设置训练集打乱顺序，为后续模型训练做准备。

```python
train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx), batch_size=batch_size, shuffle=False)
```

### 4. 封装训练与测试函数

- #### i. 初始化
  - 函数接收三个参数：model（待训练模型）、optimizer（优化器）、epochs（训练轮数，默认10轮）。
  - 创建 losses 和 accs 两个空列表，用于存放每轮测试集上的平均损失和准确率，方便后续画图。

- #### ii. 训练阶段 (Training)
  - ```model.train()```：将模型切换到训练模式。
  - ```out = model(x).logits```：Inception-v3 在训练模式下会启用辅助分类器，输出的是一个包含多个元素的元组，所以必须用 .logits 提取最终的预测得分。
  > 执行：梯度清零 → 前向传播 → 计算交叉熵损失 → 反向传播 → 更新权重。

- #### iii. 测试阶段 (Evaluation)
  - ```model.eval()``` 和 ```with torch.no_grad()```：将模型切换到评估模式并关闭梯度计算（节省内存、加快速度）。
  >  遍历测试集进行推理。累加每个批次的 Loss（乘以 x.size(0) 算出总损失），并统计预测正确的样本数量。

- #### iv. 指标计算与返回
  - ```acc = correct / len(test_loader.dataset)```：修复了原参考代码的致命错误，用正确数除以整个测试集的样本总数。
  - ```avg_loss = total_loss / len(test_loader.dataset)```：同样除以总样本数，算出真实的平均损失。
  > 将数据存入列表，打印日志，并最终 return losses, accs，供外部画图使用。


```python
def train_and_evaluate(model, optimizer, epochs=10):
    losses, accs = [], []
    for epoch in range(epochs):
        # --- 训练阶段 ---
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            # Inception-v3 在训练模式下有辅助分类器，必须取 .logits
            out = model(x).logits 
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        # --- 测试阶段 ---
        model.eval()
        correct, total_loss = 0, 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x) # 评估模式下直接输出 Tensor
                total_loss += F.cross_entropy(out, y).item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()

        acc = correct / len(test_loader.dataset)    
        avg_loss = total_loss / len(test_loader.dataset)
        losses.append(avg_loss)
        accs.append(acc)
        print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
        
    return losses, accs
```

## 三、实验结果与分析


## 四、实验总结与心得
