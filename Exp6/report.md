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

## 三、实验结果与分析


## 四、实验总结与心得
