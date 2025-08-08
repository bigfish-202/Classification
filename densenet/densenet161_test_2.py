import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 定义类别名称（根据你的模型进行调整）
class_names = ['CK', 'HG', 'LG', 'MG']

# 加载模型
model = models.resnet50(weights=None)
model_weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/resnet50_0.001_60_8/densenet161_0.001_60_epoch_60.pth'
model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cuda')))
model = model.cuda()
model.eval()

# 图片预处理
def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])



    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)
    return image

# 预测并显示结果
def predict_and_display(image_path):
    image_tensor = process_image(image_path).cuda()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top_probs, top_classes = probabilities.topk(4)
        top_probs = top_probs.cpu().numpy().flatten()
        top_classes = top_classes.cpu().numpy().flatten()

        # 显示图片和预测结果
        image = Image.open(image_path)
        plt.imshow(image)
        plt.axis('off')
        # title = '\n'.join(f'{class_names[i]}: {top_probs[j] * 100:.2f}%'
        #                   for j, i in enumerate(top_classes)
        #                   if i < len(class_names))
        # title = '\n'.join(f'{class_names[i]}: {top_probs[i] * 100:.2f}%' for i in range(len(class_names)))
        # title = '\n'.join(f'{class_names[top_classes[i]]}: {top_probs[i] * 100:.2f}%' for i in range(len(top_classes)))
        title = '\n'.join(f'{class_names[top_classes[i]]}: {top_probs[i] * 100:.2f}%'
                          for i in range(len(top_classes)) if top_classes[i] < len(class_names))

        plt.title(title)
        plt.show()

# 指定待测试的图片路径
image_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/all_val/MG/IMG_20200821_082936.jpg'  # 替换为你的图片路径
predict_and_display(image_path)
