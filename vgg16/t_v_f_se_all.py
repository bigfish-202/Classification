import os
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torchvision.models import VGG16_Weights
import torch.nn.functional as F


class_names = ['CK', 'HG', 'LG', 'MG']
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
# 自定义的 VGG16 模型类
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
    test_set = My_Dataset_test('F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/tupian_1', transform=transform)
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
    # 创建模型实例，加载模型权重
    num_classes = 4  # 您的类别数
    model = VGG16FPNWithAttention(num_classes)

    # 加载你自己训练的模型权重
    model_weights_path = r'F:\python\pythonProject\PythonClass\experiment\bankuais\models\VGG16_FPN_SE\VGG16_FPN_SE_epoch_60.pth'
    model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cuda')))  # 正确加载权重

    model.cuda()  # 确保此时的model仍然是模型实例

    test(model)  # 运行测试
