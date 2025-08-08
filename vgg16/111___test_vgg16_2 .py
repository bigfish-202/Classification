import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 定义类别名称
class_names = ['CK', 'HG', 'LG', 'MG']

# 定义类别之间的距离矩阵
distance_matrix = np.array([
    [0, 3, 1, 2],
    [3, 0, 2, 1],
    [1, 2, 0, 1],
    [2, 1, 1, 0]
])

# 加载模型
# model = models.vgg16(pretrained=False)  # 使用pretrained=False确保不加载预训练权重
# num_classes = 4
# model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)  # 修改输出层

# 加载自定义权重
model = models.vgg16(weights=None)
model_weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/vgg16_60_0.001_16/vgg16_60_0.001_16_epoch_60.pth'
model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cuda')))
model = model.cuda()
model.eval()

# 图片预处理函数
def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)
    return image

# 预测并显示结果函数
def predict_and_display(image_path):
    true_label_name = Path(image_path).parts[-2]
    if true_label_name not in class_names:
        print(f"Error: '{true_label_name}' is not a recognized class name.")
        return
    image_tensor = process_image(image_path).cuda()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top_prob, top_class = probabilities.topk(1)
        predicted_index = top_class.cpu().numpy().flatten()[0]
    distance = distance_matrix[class_names.index(true_label_name), predicted_index]
    inaccuracy_rate = distance / np.max(distance_matrix)
    image = Image.open(image_path)
    plt.imshow(image)
    plt.axis('off')
    title = f'True: {class_names[class_names.index(true_label_name)]} - Predicted: {class_names[predicted_index]}\nProbability: {top_prob.cpu().numpy().flatten()[0] * 100:.2f}%\nDistance: {distance}\nInaccuracy Rate: {inaccuracy_rate * 100:.2f}%'
    plt.title(title)
    plt.show()

# 使用示例
image_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/train_test/CK/IMG_20200815_163725.jpg'
predict_and_display(image_path)
