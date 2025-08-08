import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# 定义类别名称
class_names = ['CK', 'HG', 'LG', 'MG']

# 创建模型
class CustomVGG16(torch.nn.Module):
    def __init__(self, num_classes):
        super(CustomVGG16, self).__init__()
        self.features = torch.hub.load('pytorch/vision:v0.10.0', 'vgg16', weights=None).features
        self.avgpool = torch.nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(512 * 7 * 7, 4096),
            torch.nn.ReLU(True),
            torch.nn.Dropout(),
            torch.nn.Linear(4096, 4096),
            torch.nn.ReLU(True),
            torch.nn.Dropout(),
            torch.nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# 加载训练好的权重
model_weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/VGG16_FPN_SE/VGG16_FPN_SE_epoch_60.pth'
num_classes = len(class_names)
model = CustomVGG16(num_classes)
state_dict = torch.load(model_weights_path, map_location=torch.device('cpu'))

# 更新权重映射，将权重加载到自定义模型中
model_dict = model.state_dict()
for key in state_dict.keys():
    if key.startswith('features'):
        model_dict[key] = state_dict[key]
    elif key.startswith('avgpool'):
        model_dict[key] = state_dict['lateral5']
    elif key.startswith('classifier'):
        model_dict[key] = state_dict['head']
model.load_state_dict(model_dict)

# 设置模型为评估模式
model.eval()

# 图片预处理
def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)
    return image

# 对文件夹中的所有图片进行分类，并计算准确度
def calculate_accuracy(folder_path):
    num_correct = 0
    total_images = 0

    for subdir, dirs, files in os.walk(folder_path):
        for filename in files:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(subdir, filename)
                image_tensor = process_image(image_path)

                with torch.no_grad():
                    outputs = model(image_tensor)
                    _, predicted = torch.max(outputs, 1)
                    predicted_label = class_names[predicted.item()]

                true_label = Path(subdir).name
                if predicted_label == true_label:
                    num_correct += 1

                total_images += 1

    accuracy = (num_correct / total_images) * 100
    return accuracy

# 使用示例
folder_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/tupian_2'
accuracy = calculate_accuracy(folder_path)
print(f"Classification accuracy: {accuracy:.2f}%")
