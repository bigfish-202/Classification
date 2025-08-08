import torch
import torch.nn as nn

class VGG(nn.Module):
    def __init__(self, features, num_classes=1000, init_weights=True):
        super(VGG, self).__init__()
        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        if init_weights:
            self._initialize_weights()
#vgg16基础的forward
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
#提取第22层特征  
#    def forward(self, x):
#        feature_list = []
#         for i, layer in enumerate(self.features):
 #            x = layer(x)
# #             if i == 21:  # 提取第22层特征 (从0开始计数，所以21是第22层)
 #                feature_list.append(x)
 #        x = self.avgpool(x)
 #        x = torch.flatten(x, 1)
  #       x = self.classifier(x)
 #        return x, feature_list[0]  # 返回最后的输出和第22层特征
    
# 提取第22层和第35层特征
#    def forward(self, x):
#        feature_22 = None
#        feature_35 = None
#        for i, layer in enumerate(self.features):
#            x = layer(x)
#            if i == 21:  # 提取第22层特征 (从0开始计数，所以21是第22层)
#                feature_22 = x
#            if i == 34:  # 提取第35层特征 (从0开始计数，所以34是第35层)
#                feature_35 = x
#        x = self.avgpool(x)
#        x = torch.flatten(x, 1)
#        x = self.classifier(x)
#        return x, feature_22, feature_35  # 返回最后的输出和第22层、第35层特征


    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

def make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

cfgs = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}

def vgg16(pretrained_weights_path=None, num_classes=1000, progress=True):
    model = VGG(make_layers(cfgs['D']), num_classes=num_classes, init_weights=True)
    if pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        state_dict.pop('classifier.6.weight')
        state_dict.pop('classifier.6.bias')
        model.load_state_dict(state_dict, strict=False)
    return model
