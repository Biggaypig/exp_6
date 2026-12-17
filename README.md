# 实验六 Inception网络

## 实验目的

实现一个使用 Inception-v3 预训练模型对 Fashion-MNIST 数据集进行微调（Fine-tuning）的分类任务

## 实验内容

1. 成功运行并分析结果
2. 完成实验报告

## 实验结果与分析

1. 导入必要的PyTorch库和工具


```python
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset, DataLoader
#from torchsummary import summary
import numpy as np
```

torch:PyTorch深度学习框架核心  
torch.nn: 神经网络模块  
torch.nn.functional: 函数式接口  
torch.optim: 优化算法    
torchvision: 计算机视觉相关工具,包含datasets(常用数据集)、transforms(数据预处理变换)和models(预训练模型)  
torch.utils.data数据处理工具:包含Subset(从数据集中创建子集)和DataLoader(数据加载器，支持批处理、打乱等)  
numpy:科学计算库，通常用于数值运算

由于本实验容易遇到Python进程里加载了多个libiomp5md.dll,导致OpenMP 运行库重复加载,所以要导入os库并在导入torch库前设置"KMP_DUPLICATE_LIB_OK"参数为True

2. 设置超参数和设备


```python
batch_size =32 
device = torch.device('cuda' if torch.cuda.is_available()else 'cpu')
```

批处理大小即每次训练或测试时处理的样本数量=32，这里批次大小根据自己GPU情况调整即可    
检测系统是否支持CUDA（GPU加速），如果有GPU则使用'cuda'，否则使用'cpu'，这是PyTorch的标准做法，确保代码在不同硬件上都能运行  

3. 数据预处理


```python
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
```

transforms.Compose()：将多个图像变换组合成一个管道，按顺序依次执行  
transforms.Resize(299)：将图像大小调整为299×299像素，Inception-v3模型要求输入尺寸为299×299，但上采样可能导致图像模糊，损失细节  
transforms.Grayscale(num_output_channels=3)：将单通道灰度图转换为三通道，Inception-v3在ImageNet（RGB三通道）上预训练，期望三通道输入  
transforms.ToTensor()：将PIL图像或NumPy数组转换为PyTorch张量  
从(H×W×C)变为(C×H×W)将像素值从[0, 255]转换为[0.0, 1.0]

4. 数据集加载和划分 


```python
# 完整数据集加载
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

# 子采样
n = 50
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)
```

数据集加载：  
datasets.FashionMNIST()参数：  
'data'：数据集存储目录  
train=True/False：加载训练集/测试集  
download=True：如果本地不存在则下载  
transform=transform：应用之前定义的预处理管道  
Fashion-MNIST数据集：  
10个服装类别（T恤、裤子、套衫等），训练集：60,000张28×28灰度图像，测试集：10,000张图像  

子采样实现：  
n=50：采样比例因子，实际使用数据量为原数据集的1/50，这里根据自己硬件配置选择即可    
np.random.default_rng(42)：创建随机数生成器，42是随机种子，确保结果可重现  
rng.choice()参数：  
len(train_full)：总样本数（60,000）  
len(train_full) // n：采样数量（400）  
replace=False：无放回抽样，确保每个样本只选一次  
计算采样数量：  
训练集：60,000 ÷ 150 = 400张  
测试集：10,000 ÷ 150 ≈ 67张  

5. 数据加载器创建


```python
train_loader = DataLoader(Subset(train_full, train_idx),
                          batch_size=batch_size, shuffle=True)
test_loader = DataLoader(Subset(test_full, test_idx),
                         batch_size=batch_size, shuffle=False)
```

Subset()：从完整数据集中创建子集，只包含选定的索引对应的样本  
DataLoader()参数：  
batch_size=batch_size：每个批次32个样本  
shuffle=True/False：  
训练集：打乱顺序，防止模型学习到数据顺序  
测试集：保持顺序，便于结果分析  

6. 模型构建和修改


```python
# 加载预训练模型
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)

# 关闭辅助分类器
model.aux_logits = False

# 替换全连接层
model.fc = nn.Linear(model.fc.in_features, 10)

# 移动到设备
model = model.to(device)
```

models.inception_v3()：加载Inception-v3架构，weights=models.Inception_V3_Weights.DEFAULT：加载预训练权重（ImageNet），这是迁移学习的核心：利用在大规模数据集上学到的特征  
model.aux_logits = False：Inception-v3在训练时使用两个辅助分类器帮助梯度传播，如果不关闭，前向传播会返回两个输出（主输出和辅助输出）  
model.fc = nn.Linear(model.fc.in_features, 10)：  
原全连接层：输入2048维，输出1000维（ImageNet类别）  
新全连接层：输入2048维，输出10维（Fashion-MNIST类别）  
参数计算：2048×10 + 10（偏置）= 20,490个参数  
model.to(device)：将模型所有参数和缓冲区移动到指定设备，如果设备是CUDA，使用GPU加速计算

7. 优化器设置


```python
optimizer = optim.Adam(model.parameters(), lr=1e-4)
```

model.parameters()：需要优化的所有参数  
lr=1e-4：学习率=0.0001  
因为预训练模型已经接近最优，微调需要较小的学习率避免破坏已有特征，而且只训练最后一层，较大的学习率可能导致不稳定

8.循环训练与结果分析


```python
epochs = 10
accs, losses = [], []

for epoch in range(epochs):
    # 训练模式
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
    #循环评估
    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()
    
    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
```

    epoch 0: loss=0.8093, acc=0.7550
    epoch 1: loss=0.4409, acc=0.8400
    epoch 2: loss=0.4204, acc=0.8450
    epoch 3: loss=0.5511, acc=0.8150
    epoch 4: loss=0.6105, acc=0.8100
    epoch 5: loss=0.4066, acc=0.8850
    epoch 6: loss=0.4602, acc=0.8600
    epoch 7: loss=0.3849, acc=0.8950
    epoch 8: loss=0.6167, acc=0.8300
    epoch 9: loss=0.6401, acc=0.8400
    

循环训练:
epochs = 10：整个数据集通过模型10次，对于小数据集，10个epoch足够  
accs, losses = [], []：记录每个epoch的准确率和损失，用于后续分析和可视化  
model.train()：将模型设置为训练模式  
for x, y in train_loader:：迭代所有训练批次,x：图像张量，形状为[16, 3, 299, 299]，y：标签张量，形状为[16]  
.to(device)：将数据移动到与模型相同的设备，避免CPU-GPU数据传输开销  
optimizer.zero_grad()：清空之前的梯度  
out = model(x)：前向传播，输出形状：[16, 10]（批次大小×类别数）  
F.cross_entropy(out, y)：计算交叉熵损失  
loss.backward()：反向传播，计算所有参数的梯度，使用链式法则从输出层向输入层传播  
optimizer.step()：根据梯度更新参数，更新公式：θ = θ - lr * ∇θ  

结果评估:
model.eval()：将模型设置为评估模式  
with torch.no_grad():禁用梯度计算，减少内存消耗，加快前向传播速度，防止意外修改模型参数  
F.cross_entropy(out, y).item()：累加每个批次的损失  
(out.argmax(1) == y).sum().item()：  
out.argmax(1)：获取每个样本预测的类别索引（维度1是类别维度）  
== y：与真实标签比较，返回布尔张量  
.sum()：统计True的数量（正确预测数）  
.item()：转换为Python整数  

从输出结果来看，训练10个epoch后，模型在测试集上的准确率最高达到了89.50%,损失函数在0.38左右。  
需要注意的是，由于采用了子采样所以n设置的越大，训练速度越快，但准确率可能没有使用全数据集高。此外，如果数据量太小，每个epoch的准确率和损失波动会比较大

## 实验小结

本次实验使用 PyTorch 对预训练的 Inception-v3 模型进行微调，实现了对 Fashion-MNIST 服装图像的分类。通过实验，进一步理解了迁移学习利用预训练模型提取图像特征的基本思想，熟悉了图像尺寸调整、通道转换、数据加载以及修改模型分类层的过程。  
实验采用交叉熵损失函数和 Adam 优化器进行训练。经过 10 轮训练，模型在测试子集上的最高准确率达到 89.50%。训练过程中准确率和损失存在一定波动，模型表现受到数据量大小的影响。
