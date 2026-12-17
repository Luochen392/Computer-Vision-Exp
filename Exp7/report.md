# 实验七：ResNet 残差网络

202410315051-人工智能242-周落尘

## 一、实验目的

本次实验基于ResNet-18官方网络架构及其预训练权重，以MNIST数据集为分类任务构建分类模型。实验通过加载预训练的ResNet-18模型，旨在加深对残差网络结构特点及迁移学习基本原理的理解。

## 二、实验内容

### 1. 导入必要库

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

```python

```

### 3. 加载数据

```python

```

### 4. 导入官方模型

```python

```

### 5. 训练及测试

```python

```

### 6. 可视化训练结果

```python

```

### 7. 混淆矩阵

```python

```

### 8. 迁移学习对比

```python

```

## 三、实验结果与分析

## 四、实验心得与总结
