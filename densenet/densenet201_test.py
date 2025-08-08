import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models

# 测试集数据加载器
class My_Dataset_test(Dataset):
    def __init__(self, filename, transform=None):
        self.filename = filename
        self.transform = transform
        self.image_name, self.label_image = self.operate_file()

    def __len__(self):
        return len(self.image_name)

    def __getitem__(self, idx):
        image_path = self.image_name[idx]
        image = Image.open(image_path).convert('RGB')  # 确保图像是RGB格式
        if self.transform:
            image = self.transform(image)
        label = self.label_image[idx]
        label = torch.tensor(label, dtype=torch.long)
        return image, label

    def operate_file(self):
        dir_list = os.listdir(self.filename)
        name_list = []
        label_list = []

        for label, dir_name in enumerate(dir_list):
            dir_path = os.path.join(self.filename, dir_name)
            image_files = os.listdir(dir_path)
            for img_file in image_files:
                img_path = os.path.join(dir_path, img_file)
                if os.path.isfile(img_path):  # 确保是文件
                    name_list.append(img_path)
                    label_list.append(label)  # 使用文件夹的索引作为标签

        return name_list, label_list


def test(model):
    # 批量数目
    batch_size = 10
    # 预测正确个数
    correct = 0
    # 处理数据
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    # 加载数据
    test_set = My_Dataset_test('/root/autodl-tmp/bankuais/picture_datas/640_test', transform=transform)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    model.eval()  # 将模型设置为评估模式

    with torch.no_grad():  # 在这个with语句下，不计算梯度
        for batch_data, batch_label in test_loader:
            # 放入GPU中
            batch_data, batch_label = batch_data.cuda(), batch_label.cuda()
            # 预测
            prediction = model(batch_data)
            # 将预测值中最大的索引取出，其对应了不同类别值
            predicted = torch.max(prediction.data, 1)[1]
            # 获取准确个数
            correct += (predicted == batch_label).sum().item()
    print('准确率: {:.2f} %'.format(100.0 * correct / len(test_loader.dataset)))


if __name__ == '__main__':
    # 创建模型实例，不使用预设的权重
    model = models.densenet201(weights=None)

    # 修改模型的分类器层以适应您的分类任务
    num_classes = 4  # 您的类别数
    model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)

    # 加载你自己训练的模型权重
    model_weights_path = '/root/autodl-tmp/bankuais/models/densenet201_fuwuqi/best_densenet201_jichu_1.pth'
    model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cuda')))  # 正确加载权重

    model.cuda()  # 确保此时的model仍然是模型实例

    model.eval()  # 设置为评估模式

    test(model)  # 运行测试
