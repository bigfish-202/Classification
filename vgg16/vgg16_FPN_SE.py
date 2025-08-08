import os
from PIL import Image
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import vgg16, VGG16_Weights
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import torch.nn.functional as F




class SEBlock(nn.Module):
    """实现 Squeeze-and-Excitation 模块"""
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class VGG16FPNWithAttention(nn.Module):
    def __init__(self, num_classes):
        super(VGG16FPNWithAttention, self).__init__()
        # 加载预训练的 VGG16 模型并提取特征层
        vgg = models.vgg16(weights=VGG16_Weights.DEFAULT).features
        self.layer1 = nn.Sequential(*vgg[:5])    # Conv1
        self.layer2 = nn.Sequential(*vgg[5:10])  # Conv2
        self.layer3 = nn.Sequential(*vgg[10:17]) # Conv3
        self.layer4 = nn.Sequential(*vgg[17:24]) # Conv4
        self.layer5 = nn.Sequential(*vgg[24:31]) # Conv5

        # 侧连通层，与 VGG16 特征层通道数保持一致
        self.lateral5 = nn.Conv2d(512, 256, 1)
        self.lateral4 = nn.Conv2d(512, 256, 1)
        self.lateral3 = nn.Conv2d(256, 256, 1)
        self.lateral2 = nn.Conv2d(128, 256, 1)
        self.lateral1 = nn.Conv2d(64, 256, 1)

        # 注意力模块（SE 块）
        self.se_block5 = SEBlock(256)
        self.se_block4 = SEBlock(256)
        self.se_block3 = SEBlock(256)
        self.se_block2 = SEBlock(256)

        # 输出头部进行分类
        self.head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, 1)
        )

    def _upsample_add(self, x, y):
        """上采样并与另一特征图相加"""
        return F.interpolate(x, size=y.shape[2:], mode='nearest') + y

    def forward(self, x):
        # 获取 VGG 的各层特征
        c1 = self.layer1(x)  # Conv1
        c2 = self.layer2(c1) # Conv2
        c3 = self.layer3(c2) # Conv3
        c4 = self.layer4(c3) # Conv4
        c5 = self.layer5(c4) # Conv5

        # 构建特征金字塔，应用注意力机制
        p5 = self.se_block5(self.lateral5(c5))
        p4 = self.se_block4(self._upsample_add(p5, self.lateral4(c4)))
        p3 = self.se_block3(self._upsample_add(p4, self.lateral3(c3)))
        p2 = self.se_block2(self._upsample_add(p3, self.lateral2(c2)))
        p1 = self._upsample_add(p2, self.lateral1(c1))

        # 使用头部进行分类输出
        out = self.head(p1)
        out = F.adaptive_avg_pool2d(out, (1, 1)).view(out.size(0), -1)

        return out


class_names = ['CK', 'HG',  'LG','MG']
class MyDataset(Dataset):
    def __init__(self, image_paths, labels,  transform=None):
        # self.root_dir = root_dir
        # self.num_classes = num_classes  # 添加类别总数

        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform


        # self._init_dataset()




    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        idx = idx % len(self.image_paths)  # 这将确保idx不会超出范围
        image_path = self.image_paths[idx]
        image = Image.open(image_path)
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        label = torch.tensor(label, dtype=torch.long)
        return image, label




def load_data(root_dir):
    image_paths = []
    labels = []
    class_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    label_map = {class_dir: i for i, class_dir in enumerate(class_dirs)}

    for class_dir in class_dirs:
        class_path = os.path.join(root_dir, class_dir)
        files = [os.path.join(class_path, f) for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
        image_paths.extend(files)
        labels.extend([label_map[class_dir]] * len(files))

    return image_paths, labels

def create_datasets(root_dir, test_size=0.3, transform=None):
    image_paths, labels = load_data(root_dir)
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        image_paths, labels, test_size=test_size, stratify=labels)
    train_dataset = MyDataset(train_paths, train_labels, transform=transform)
    test_dataset = MyDataset(test_paths, test_labels, transform=transform)
    return train_dataset, test_dataset

# 示例距离矩阵
distance_matrix = np.array([
    [0, 3, 1, 2],
    [3, 0, 2, 1],
    [1, 2, 0, 1],
    [2, 1, 1, 0]
])




def test(model, device, test_loader, loss_func):
    model.eval()
    total_loss = 0.0
    correct = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = loss_func(outputs, labels)
            total_loss += loss.item()


            pred = outputs.argmax(dim=1, keepdim=True)
            correct += pred.eq(labels.view_as(pred)).sum().item()


            all_preds.extend(pred.view(-1).cpu().numpy())
            all_labels.extend(labels.view(-1).cpu().numpy())

    test_loss = total_loss / len(test_loader)
    test_accuracy = 100. * correct / len(test_loader.dataset)
    print(
        f'Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({test_accuracy:.2f}%)')
    # 计算和打印详细的性能指标
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names))
    return test_loss, test_accuracy, report

epochs=60
batch_size=16
lr=0.001

def train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs):
    train_losses = []
    test_losses = []  # 新增列表以记录测试损失
    test_accuracies = []
    avg_gradients_per_epoch = []  # 用于存储每个epoch的平均梯度


    for epoch in range(epochs):
        model.train()
        avg_grads = []  # 收集该epoch内所有batch的梯度
        total_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # 监控梯度
            for param in model.parameters():
                if param.grad is not None:
                    avg_grads.append(param.grad.abs().mean().item())


        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 计算该epoch的平均梯度并收集
        epoch_avg_grad = np.mean(avg_grads)
        avg_gradients_per_epoch.append(epoch_avg_grad)
        print(f"Epoch {epoch + 1}, Average gradient: {np.mean(avg_grads)}")


        test_loss, test_accuracy, _ = test(model, device, test_loader, loss_func)  # 接收返回的测试损失和准确率
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)

        # Save model after each epoch

        model_save_dir = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/VGG16_FPN_SE'
        # 把训练模型保存在一个文件夹下
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
        torch.save(model.state_dict(), os.path.join(model_save_dir, f'VGG16_FPN_SE_epoch_{epoch + 1}.pth'))
        print(f'Epoch {epoch + 1}: Train Loss: {avg_train_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')

    # 绘制训练和测试损失
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), train_losses, marker='o', label='Training Loss')
    plt.plot(range(1, epochs + 1), test_losses, marker='x', label='Test Loss')
    plt.title('Training and Testing Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()  # 布局调整应该在保存和展示之前进行
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/VGG16_FPN_SE/training_testing_loss.png')
    plt.show()

    # 绘制测试准确率
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), test_accuracies, marker='o', color='red', label='Test Accuracy')
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/VGG16_FPN_SE/test_accuracy.png')
    plt.show()

    # 绘制每个时期的平均梯度
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), avg_gradients_per_epoch, color='blue', label='Average Gradient per Epoch')
    plt.title('Average Gradient per Epoch')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/VGG16_FPN_SE/average_gradient_per_epoch.png')
    plt.show()




if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 创建数据集
    train_dataset, test_dataset = create_datasets(
        'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/tupian_1', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    # 现在你可以继续使用train_loader和test_loader进行训练和测试。


    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4  # 类别数
    model = VGG16FPNWithAttention(num_classes).to(device)

    # model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    # model.to(device)


    optimizer = optim.SGD(model.parameters(), lr,momentum=0.9)
    loss_func = nn.CrossEntropyLoss()

    # 训练和验证模型
    train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs)




