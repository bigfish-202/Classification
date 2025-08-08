import os
from PIL import Image
import torch
from torchvision.models import densenet161, DenseNet161_Weights
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import densenet161, DenseNet161_Weights
import matplotlib.pyplot as plt


class MyDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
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
        image_path = self.image_paths[idx]
        image = Image.open(image_path)
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        label = torch.tensor(label, dtype=torch.long)
        return image, label





def train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs=5):
    train_losses = []
    test_accuracies = []
    test_losses = []  # 新增列表以记录测试损失

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        test_loss, test_accuracy = test(model, device, test_loader, loss_func)  # 接收返回的测试损失和准确率
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)

        # Saving model

        model_save_dir = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/densenet161_5_0.001'
        # 把训练模型保存在一个文件夹下
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
        torch.save(model.state_dict(), os.path.join(model_save_dir, f'densenet161_5_0.001_epoch_{epoch + 1}.pth'))
        print(f'Epoch {epoch + 1}: Train Loss: {avg_train_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')
# Plotting
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), train_losses, marker='o', label='Training Loss')
    plt.plot(range(1, epochs + 1), test_losses, marker='x', label='Test Loss')  # 新增绘制测试损失的代码
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), test_accuracies, marker='o', color='red', label='Test Accuracy')
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()

    plt.tight_layout()
    plt.savefig(
            'F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/resnet50_0.001_3.png')  # 保存图像到指定路径
    plt.show()

def test(model, device, test_loader, loss_func):
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = loss_func(outputs, labels)
            total_loss += loss.item()
            pred = outputs.argmax(dim=1, keepdim=True)
            correct += pred.eq(labels.view_as(pred)).sum().item()
    test_loss = total_loss / len(test_loader)
    test_accuracy = 100. * correct / len(test_loader.dataset)
    print(
        f'Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({test_accuracy:.2f}%)')
    return test_loss, test_accuracy



if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_set = MyDataset('F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/in_ep_train', transform=transform)
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    test_set = MyDataset('F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/in_ep_val', transform=transform)
    test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = densenet161(weights=DenseNet161_Weights.DEFAULT)
    model.classifier = nn.Linear(2208, 4)  # Adjust according to your dataset
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    loss_func = nn.CrossEntropyLoss()

    train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs=5)
