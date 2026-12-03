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

## 三、实验结果与分析


## 四、实验总结与心得
