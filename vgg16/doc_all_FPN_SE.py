import os
import shutil
from pathlib import Path
from PIL import Image

import torch

from torchvision.models import vgg16
import torch.nn.functional as F
from torchvision import transforms

# 定义类别名称
class_names = ['CK', 'HG', 'LG', 'MG']
num_classes = len(class_names)  # 修改这里

class CustomVGG16(torch.nn.Module):
    def __init__(self, num_classes):
        super(CustomVGG16, self).__init__()
        self.features = vgg16(weights=None).features
        self.avgpool = torch.nn.AdaptiveAvgPool2d((7, 7))  # 添加平均池化层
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
        x = self.avgpool(x)  # 使用平均池化层
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# 创建自定义的VGG16模型实例
model = CustomVGG16(num_classes)

# 加载自定义的权重文件
model_weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/VGG16_FPN_SE/VGG16_FPN_SE_epoch_60.pth'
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

# 如果您使用 CUDA
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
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

# 预测单张图片
def predict_image(image_path):
    image_tensor = process_image(image_path).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)  # 修改这里
        top_prob, top_class = probabilities.topk(1)
        predicted_label = class_names[top_class.cpu().numpy()[0][0]]
    return predicted_label

# 创建目标文件夹
def create_folder_if_not_exists(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

# 遍历文件夹并预测每张图片，然后移动到相应的分类文件夹
def classify_images(folder_path):
    results = []
    for subdir, dirs, files in os.walk(folder_path):
        for filename in files:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(subdir, filename)
                predicted_label = predict_image(image_path)
                true_label = Path(subdir).name

                # 创建目标文件夹
                target_folder = Path(folder_path) / predicted_label
                create_folder_if_not_exists(target_folder)

                # 移动图片到新的文件夹
                target_path = target_folder / filename
                shutil.move(image_path, target_path)

                results.append((filename, true_label, predicted_label, str(target_path)))
    return results

# 使用示例
folder_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/tupian_2'
results = classify_images(folder_path)
for result in results:
    print(f"File: {result[0]}, True: {result[1]}, Predicted: {result[2]}, New Path: {result[3]}")
