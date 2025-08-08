import torch
from torchvision import models, transforms
from PIL import Image
import os
from pathlib import Path
import shutil  # 用于移动文件
import torch
from torchvision import models
# 定义类别名称
class_names = ['CK', 'HG', 'LG', 'MG']



# 定义类别数量
num_classes = 4

# 加载预定义的 ResNet 模型
model = models.resnet50(weights=None)  # 根据权重文件匹配的模型类型调整

# 修改分类器的最后一层（如果你是用的是ResNet，可能需要根据需要修改这部分）
num_ftrs = model.fc.in_features
model.fc = torch.nn.Linear(num_ftrs, num_classes)

# 加载自定义的权重文件
model_weights_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/models/resnet50_0.001_16_1/resnet50_0.001_16_epoch_59.pth'
model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cuda')))

# 如果您使用 CUDA
model = model.cuda()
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
    image_tensor = process_image(image_path).cuda()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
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
folder_path = 'F:/python/pythonProject/PythonClass/experiment/bankuais/pictures_data/train_test'
results = classify_images(folder_path)
for result in results:
    print(f"File: {result[0]}, True: {result[1]}, Predicted: {result[2]}, New Path: {result[3]}")
