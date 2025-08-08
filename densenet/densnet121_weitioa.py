import os
from PIL import Image
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# 加载和修改 densenet121 模型
def load_and_modify_densenet(weights_path, num_classes, device):
    # 使用预训练的 DenseNet121 模型
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    # 冻结卷积层参数
    for param in model.parameters():
        param.requires_grad = False

    # 替换最后的全连接层
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.6),  # 添加 Dropout
        nn.Linear(num_features, num_classes)
    )

    # 加载自定义权重
    model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
    return model.to(device)


class MyDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        idx = idx % len(self.image_paths)
        image_path = self.image_paths[idx]
        image = Image.open(image_path)
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, torch.tensor(label, dtype=torch.long)

# 加载数据集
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

# 创建数据集
def create_datasets(root_dir, test_size=0.2, transform=None):
    image_paths, labels = load_data(root_dir)
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        image_paths, labels, test_size=test_size, stratify=labels)
    train_dataset = MyDataset(train_paths, train_labels, transform=transform)
    test_dataset = MyDataset(test_paths, test_labels, transform=transform)
    return train_dataset, test_dataset

# 测试函数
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
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names))
    return test_loss, test_accuracy, report



epochs=60
batch_size=16
lr=0.001
# 训练和验证函数
def train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs):
    model.to(device)
    train_losses = []
    test_losses = []
    test_accuracies = []
    avg_gradients_per_epoch = []

    for epoch in range(epochs):
        model.train()
        avg_grads = []
        total_loss = 0.0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            for param in model.parameters():
                if param.grad is not None:
                    avg_grads.append(param.grad.abs().mean().item())

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        epoch_avg_grad = np.mean(avg_grads)
        avg_gradients_per_epoch.append(epoch_avg_grad)
        print(f"Epoch {epoch + 1}, Average gradient: {epoch_avg_grad}")

        test_loss, test_accuracy, _ = test(model, device, test_loader, loss_func)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)

        model_save_dir = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/densenet121_finetune'
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
        torch.save(model.state_dict(), os.path.join(model_save_dir, f'densenet121_finetune_epoch_{epoch + 1}.pth'))
        print(f'Epoch {epoch + 1}: Train Loss: {avg_train_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), train_losses, marker='o', label='Training Loss')
    plt.plot(range(1, epochs + 1), test_losses, marker='x', label='Test Loss')
    plt.title('Training and Testing Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/densenet121_finetune/training_testing_loss.png')
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), test_accuracies, marker='o', color='red', label='Test Accuracy')
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/densenet121_finetune/test_accuracy.png')
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), avg_gradients_per_epoch, color='blue', label='Average Gradient per Epoch')
    plt.title('Average Gradient per Epoch')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig('F:/python/pythonProject/PythonClass/experiment/bankuais/train_loss/densenet121_finetune/average_gradient_per_epoch.png')
    plt.show()

# 主函数
if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset, test_dataset = create_datasets(
        'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/tupian_1', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/densnet121_0.001_16_1'
    num_classes = 4
    model = load_and_modify_densenet(weights_path, num_classes, device)

    optimizer = Adam([
        {'params': [param for name, param in model.named_parameters() if "classifier" not in name], 'lr': 1e-5},
        {'params': model.classifier.parameters(), 'lr': 0.001}
    ])
    loss_func = nn.CrossEntropyLoss()
    train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs)
