import os
from PIL import Image
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def load_and_modify_resnet(weights_path, num_classes, device):
    # 使用正确的方式加载预训练的 ResNet50 模型
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

    # 冻结所有卷积层的参数
    for param in model.parameters():
        param.requires_grad = False

    # 替换最后的全连接层
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.6),  # 添加 Dropout
        nn.Linear(num_features, num_classes)
    )

    # 加载自定义权重
    model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
    return model.to(device)


class_names = ['CK', 'HG',  'LG','MG']
class MyDataset(Dataset):
    def __init__(self, image_paths, labels,  transform=None):
        # self.root_dir = root_dir
        # self.num_classes = num_classes  # 添加类别总数

        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform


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

def create_datasets(root_dir, test_size=0.2, transform=None):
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
    model.to(device)  # 确保模型在设备上
    train_losses = []
    test_losses = []  # 新增列表以记录测试损失
    test_accuracies = []
    avg_gradients_per_epoch = []  # 用于存储每个epoch的平均梯度

    for epoch in range(epochs):
        model.train()
        avg_grads = []  # 收集该epoch内所有batch的梯度
        total_loss = 0.0
        for data, labels in train_loader:
            # 确保所有数据在设备上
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

        model_save_dir = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/R50_FPN_1_weitiao_1'
        # 把训练模型保存在一个文件夹下
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
        torch.save(model.state_dict(), os.path.join(model_save_dir, f'R50_FPN_1_weitiao_1_epoch_{epoch + 1}.pth'))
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
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/R50_FPN_1_weitiao_1/training_testing_loss.png')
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
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/R50_FPN_1_weitiao_1/test_accuracy.png')
    plt.show()

    # 绘制每个时期的平均梯度
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), avg_gradients_per_epoch, color='blue', label='Average Gradient per Epoch')
    plt.title('Average Gradient per Epoch')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/R50_FPN_1_weitiao_1/average_gradient_per_epoch.png')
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
    weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/resnet101_0.001_16_1/resnet101_0.001_16_1_epoch_60.pth'  # 您的权重文件路径

    num_classes = 4  # 类别数
    model = load_and_modify_resnet(weights_path, num_classes, device)

    # 设置不同的学习率
    # optimizer = Adam([
    #     {'params': model.parameters(), 'lr': 1e-5},  # 较低的学习率
    #     {'params': model.fc.parameters(), 'lr': 0.001}  # 默认学习率
    # ])
    # 使用正确的参数组配置
    optimizer = Adam([
        {'params': [param for name, param in model.named_parameters() if "fc" not in name], 'lr': 1e-5},  # 只包含非 fc 层的参数
        {'params': model.fc.parameters(), 'lr': 0.001}  # 只包含 fc 层的参数
    ])
    loss_func = nn.CrossEntropyLoss()

    # 调用训练函数
    train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs)



