import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F
# 定义类别名称（根据你的模型进行调整）
from torchvision.models import VGG16_Weights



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



# 加载你自己训练的模型权重
model_weights_path = r'F:\python\pythonProject\PythonClass\experiment\bankuais\models\VGG16_FPN_SE\VGG16_FPN_SE_epoch_60.pth'

# 创建模型实例，加载模型权重
num_classes = 4  # 类别数
model = VGG16FPNWithAttention(num_classes)
model.load_state_dict(torch.load(model_weights_path, map_location=torch.device('cuda')))
model.cuda()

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
        title = '\n'.join(f'{class_names[top_classes[i]]}: {top_probs[i] * 100:.2f}%'
                          for i in range(len(top_classes)) if top_classes[i] < len(class_names))
        plt.title(title)
        plt.show()

# 指定待测试的图片路径
image_path = r'F:\python\pythonProject\PythonClass\experiment\bankuais\pictures_data\tupian_2\LG\IMG_20200815_170321.jpg'  # 替换为你的图片路径
predict_and_display(image_path)
