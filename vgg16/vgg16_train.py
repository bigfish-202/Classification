import os
from PIL import Image
import numpy as np
import time

import torch
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import vgg16, VGG16_Weights


class MyDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform # 是否对图片进行变化
        self.image_paths = []
        self.labels = []
        self._init_dataset()

    def _init_dataset(self):
        class_dirs = [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        for label, class_dir in enumerate(class_dirs):
            class_dir_path = os.path.join(self.root_dir, class_dir)
            image_files = [f for f in os.listdir(class_dir_path) if os.path.isfile(os.path.join(class_dir_path, f))]
            self.image_paths += [os.path.join(class_dir_path, f) for f in image_files]
            self.labels += [label] * len(image_files)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 由路径打开图片
        image_path = self.image_paths[idx]
        image = Image.open(image_path)
        # 是否需要处理
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        # 转为tensor对象
        label = torch.tensor(label, dtype=torch.long)
        return image, label




# 调整学习率
loss_save = []
flag = 0
lr = 0.0001


# def adjust_lr(loss):
#     global flag, lr
#     loss_save.append(loss)
#     if len(loss_save) >= 2:
#         # 如果已经训练了2次，可以判断是否收敛或波动
#         if abs(loss_save[-1] - loss_save[-2]) <= 0.0005:
#             # 如果变化范围小于0.0005，说明可能收敛了
#             flag += 1
#         if loss_save[-1] - loss_save[-2] >= 0:
#             # 如果损失值增加，也记一次
#             flag += 1
#     if flag >= 3:
#         # 如果出现3次这样的情况，需要调整学习率
#         lr /= 10
#         print('学习率已改变，变为了%s' % (lr))
#         # 并将flag清为0
#         flag = 0


# 加载预训练模型
def load_pretrained():
    path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/modelpth//vgg16-397923af.pth'  # 需要改为自己的路径
    model = vgg16()
    model.load_state_dict(torch.load(path))
    return model


def train():
    batch_size = 16# 批量训练大小
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)  # 使用最新的预训练权重
    # 定义优化器
    optimizer = optim.SGD(model.parameters(), lr=0.0001)
    # 将模型放入GPU中
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # 定义损失函数
    loss_func = nn.CrossEntropyLoss()

    # 数据增强和标准化
    # 保证这部分与训练时使用的完全一样
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    # 加载数据
    train_set = MyDataset('F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/in_af_train', transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    #epich_loss存放loss值
    epoch_losses = []
    start_time = time.time()  # 开始计时
    for epoch in range(10):  # 训练20个epoch
        epoch_start_time = time.time()  # 每个epoch的开始时间
        #初始为0
        total_loss = 0.0

        for batch_data, batch_label in train_loader:
            # 数据放入GPU中
            batch_data, batch_label = batch_data.to(device), batch_label.to(device)
            # 梯度清零
            optimizer.zero_grad()
            # 模型训练
            outputs = model(batch_data)
            # 损失值
            loss = loss_func(outputs, batch_label)
            # 反向传播
            loss.backward()
            # 梯度更新
            optimizer.step()

            total_loss += loss.item()
        epoch_loss = total_loss / len(train_loader)
        epoch_losses.append(epoch_loss)  # 收集每个epoch的平均loss

        epoch_end_time = time.time()  # 每个epoch的结束时间
        print(f'Epoch {epoch + 1}, Loss:{total_loss/len(train_loader)}, Time: {epoch_end_time - epoch_start_time:.2f} seconds')

    total_end_time = time.time()  # 训练结束时间
    print(f"Total training time: {total_end_time - start_time:.2f} seconds")

    # 绘制loss图表
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o', linestyle='-', color='b')
    plt.title('Loss During Training')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    # 在这里保存图像
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/vgg16_bankuai_10_0.0001_16.png')
    plt.show()

    # torch.save(model.state_dict(), '/home/shiyy/JHL/bankuais/models/vgg16_bankuai_10_0.001_16.pth')
    if (epoch + 1) % 1 == 0:
        model_save_path = f'F:/python/pythonProject/PythonClass/experiment/bankuais/models/densenet121_16_60_0.001_epoch_{epoch + 1}.pth'
        torch.save(model.state_dict(), model_save_path)
        print(f'Model saved to {model_save_path}')


if __name__ == '__main__':
    train()


