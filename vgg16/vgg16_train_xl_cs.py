import os
from PIL import Image
import random
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import VGG16_Weights
from torchvision import models, transforms
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from torch.utils.tensorboard import SummaryWriter
import seaborn as sns
import numpy as np


class MyDataset(Dataset):
    def __init__(self, root_dir, transform=None, train=True, split_ratio=0.7):
        self.root_dir = root_dir
        self.transform = transform
        self.train = train
        self.split_ratio = split_ratio
        self.train_data = []
        self.test_data = []
        self._init_dataset()
        self._split_dataset()

    def _init_dataset(self):
        self.all_data = []
        class_dirs = [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        for label, class_dir in enumerate(class_dirs):
            class_dir_path = os.path.join(self.root_dir, class_dir)
            image_files = [f for f in os.listdir(class_dir_path) if os.path.isfile(os.path.join(class_dir_path, f))]
            for img_file in image_files:
                full_path = os.path.join(class_dir_path, img_file)
                self.all_data.append((full_path, label))

    def _split_dataset(self):
        random.shuffle(self.all_data)
        split_point = int(len(self.all_data) * self.split_ratio)
        self.train_data = self.all_data[:split_point]
        self.test_data = self.all_data[split_point:]

    def __len__(self):
        return len(self.train_data) if self.train else len(self.test_data)

    def __getitem__(self, idx):
        dataset = self.train_data if self.train else self.test_data
        image_path, label = dataset[idx]
        
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)
        return image, label


def test(model, device, test_loader, loss_func):
    model.eval()
    total_loss = 0.0
    correct = 0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)
            loss = loss_func(outputs, labels)
            total_loss += loss.item()
            pred = outputs.argmax(dim=1, keepdim=True)
            correct += pred.eq(labels.view_as(pred)).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())
    test_loss = total_loss / len(test_loader)
    test_accuracy = 100. * correct / len(test_loader.dataset)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')
    return test_loss, test_accuracy, precision, recall, f1, all_labels, all_preds
epochs=200
lr=0.005
def train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs):
    writer = SummaryWriter('runs/vgg16_c_SGD')
    best_accuracy = 0
    metrics = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': [], 'precision': [], 'recall': [], 'f1_score': [], 'learning_rate': []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total += labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
        
        train_loss = total_loss / len(train_loader)
        train_accuracy = 100. * correct / total
        writer.add_scalar('Training Loss', train_loss, epoch)
        writer.add_scalar('Training Accuracy', train_accuracy, epoch)

        test_loss, test_accuracy, precision, recall, f1, all_labels, all_preds = test(model, device, test_loader, loss_func)
        writer.add_scalar('Test Loss', test_loss, epoch)
        writer.add_scalar('Test Accuracy', test_accuracy, epoch)
        writer.add_scalar('Precision', precision, epoch)
        writer.add_scalar('Recall', recall, epoch)
        writer.add_scalar('F1 Score', f1, epoch)

        # Updating metrics dict
        for tag, value in zip(['train_loss', 'train_acc', 'test_loss', 'test_acc', 'precision', 'recall', 'f1_score'], [train_loss, train_accuracy, test_loss, test_accuracy, precision, recall, f1]):
            metrics[tag].append(value)

        print(f'Epoch {epoch + 1}/{epochs}: Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%, Precision: {precision:.2f}, Recall: {recall:.2f}, F1 Score: {f1:.2f}')

        # Save the model if it has the best accuracy so far
        if test_accuracy > best_accuracy: 
            best_accuracy = test_accuracy
            best_model_path = '/root/autodl-tmp/bankuais/classification/vgg16/best_model_SGD.pth'
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved new best model with accuracy: {best_accuracy:.2f}%")

        # Optional: Save confusion matrix for best model
        if test_accuracy == best_accuracy:
            cm = confusion_matrix(all_labels, all_preds)
            fig, ax = plt.subplots(figsize=(10, 10))
            sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues')
            plt.xlabel('Predicted')
            plt.ylabel('True')
            writer.add_figure('Best Confusion Matrix', fig, epoch)

    for tag, values in metrics.items():
        np.save(f'metrics/{tag}.npy', np.array(values))

    writer.close()


if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset_root = '/root/autodl-tmp/bankuais/picture_datas/224'

    # 创建包含所有数据的单一数据集
    dataset = MyDataset(dataset_root, transform=transform, train=True, split_ratio=0.7)
    train_size = int(0.7 * len(dataset))
    test_size = len(dataset) - train_size

    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.vgg16(weights=VGG16_Weights.DEFAULT)  # Load a pretrained model
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    loss_func = nn.CrossEntropyLoss()

    train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs)
