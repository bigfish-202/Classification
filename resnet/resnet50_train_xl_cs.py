import os
import numpy as np
from PIL import Image
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import time  # 确保导入 time 模块
from custom_resnet import resnet101  # 确保这个导入路径是正确的

class_names = ['CK', 'HG', 'LG', 'MG']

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
        label = torch.tensor(label, dtype=torch.long)
        return image, label

def load_data_from_folder(root_dir):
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

def create_datasets(train_dir, test_dir, transform=None):
    train_paths, train_labels = load_data_from_folder(train_dir)
    test_paths, test_labels = load_data_from_folder(test_dir)
    train_dataset = MyDataset(train_paths, train_labels, transform=transform)
    test_dataset = MyDataset(test_paths, test_labels, transform=transform)
    return train_dataset, test_dataset



def test(model, device, test_loader, loss_func, epoch):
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
    print(f'Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({test_accuracy:.2f}%)')
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names))

    return test_loss, test_accuracy, report

def save_classification_metrics(metrics, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for metric_name, metric_values in metrics.items():
        np.save(os.path.join(save_dir, f"{metric_name}.npy"), np.array(metric_values))

epochs = 200
lr = 0.001

def train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs, activation_save_dir):
    train_losses = []
    test_losses = []
    test_accuracies = []
    avg_gradients_per_epoch = []

    best_accuracy = 0.0
    best_epoch = 0

    metrics = {metric: [] for metric in ['precision_ck', 'recall_ck', 'f1_ck', 'support_ck',
                                         'precision_hg', 'recall_hg', 'f1_hg', 'support_hg',
                                         'precision_lg', 'recall_lg', 'f1_lg', 'support_lg',
                                         'precision_mg', 'recall_mg', 'f1_mg', 'support_mg',
                                         'precision_overall', 'recall_overall', 'f1_overall', 'support_overall']}

    model_save_dir = '/root/autodl-tmp/bankuais/models/resnet101_fwq_fg11'
    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)

    train_loss_dir = '/root/autodl-tmp/bankuais/train_loss/resnet101_fwq_fg11'
    if not os.path.exists(train_loss_dir):
        os.makedirs(train_loss_dir)

    metrics_save_dir = os.path.join(train_loss_dir, 'metrics')
    if not os.path.exists(metrics_save_dir):
        os.makedirs(metrics_save_dir)


    
    best_model_path = os.path.join(model_save_dir, 'best_resnet101_fwq_fg11.pth')

    for epoch in range(epochs):
        torch.cuda.empty_cache()

        start_time = time.time()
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
        print(f"Epoch {epoch + 1}, Average gradient: {np.mean(avg_grads)}")

        test_loss, test_accuracy, report = test(model, device, test_loader, loss_func, epoch + 1)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)


        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)
         



        for cls in class_names:
            metrics[f'precision_{cls.lower()}'].append(report[cls]['precision'])
            metrics[f'recall_{cls.lower()}'].append(report[cls]['recall'])
            metrics[f'f1_{cls.lower()}'].append(report[cls]['f1-score'])
            metrics[f'support_{cls.lower()}'].append(report[cls]['support'])

        metrics['precision_overall'].append(report['weighted avg']['precision'])
        metrics['recall_overall'].append(report['weighted avg']['recall'])
        metrics['f1_overall'].append(report['weighted avg']['f1-score'])
        metrics['support_overall'].append(report['weighted avg']['support'])

        #torch.save(model.state_dict(), os.path.join(model_save_dir, f'resnet50_jichu_fuwu1_epoch_{epoch + 1}.pth'))
        print(f'Epoch {epoch + 1}: Train Loss: {avg_train_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')

        np.save(os.path.join(train_loss_dir, 'train_losses.npy'), train_losses)
        np.save(os.path.join(train_loss_dir, 'test_losses.npy'), test_losses)
        np.save(os.path.join(train_loss_dir, 'test_accuracies.npy'), test_accuracies)
        np.save(os.path.join(train_loss_dir, 'avg_gradients_per_epoch.npy'), avg_gradients_per_epoch)

        end_time = time.time()
        epoch_duration = end_time - start_time
        print(f'Epoch {epoch + 1} duration: {epoch_duration:.2f} seconds')

    save_classification_metrics(metrics, metrics_save_dir)

    print(f'Best Test Accuracy: {best_accuracy:.2f}% at epoch {best_epoch}')

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), train_losses, marker='o', label='Training Loss')
    plt.plot(range(1, epochs + 1), test_losses, marker='x', label='Test Loss')
    plt.title('Training and Testing Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(train_loss_dir, 'training_testing_loss.png'))
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), test_accuracies, marker='o', color='red', label='Test Accuracy')
    plt.title('Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(train_loss_dir, 'test_accuracy.png'))
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 1, 1)
    plt.plot(range(1, epochs + 1), avg_gradients_per_epoch, color='blue', label='Average Gradient per Epoch')
    plt.title('Average Gradient per Epoch')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(train_loss_dir, 'average_gradient_per_epoch.png'))
    plt.show()

if __name__ == '__main__':
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop((224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset, test_dataset = create_datasets('/root/autodl-tmp/bankuais/picture_datas/640_train', '/root/autodl-tmp/bankuais/picture_datas/640_test', transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 4

    # 使用自定义的 ResNet101 模型和预训练权重
    pretrained_weights_path = '/root/autodl-tmp/bankuais/bankuais/modelpth/resnet101.pth'
    model = resnet101(pretrained=False)
    model.load_state_dict(torch.load(pretrained_weights_path), strict=False)

    # 重新定义模型的最后一层
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_func = nn.CrossEntropyLoss()

 

    activation_save_dir = '/root/autodl-tmp/bankuais/activations/resnet101_fwq_fg11'
    if not os.path.exists(activation_save_dir):
        os.makedirs(activation_save_dir)

    train_and_validate(model, train_loader, test_loader, optimizer, loss_func, device, epochs, activation_save_dir)
