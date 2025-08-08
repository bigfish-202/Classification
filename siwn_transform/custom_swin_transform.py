import os
import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

# 定义模型的URL
model_urls = {
    'swin_t': 'https://download.pytorch.org/models/swin_t-704ceda3.pth',

}

class SwinTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24]):
        super(SwinTransformer, self).__init__()
        # 初始化参数和构建模型
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]

        # 构建patch嵌入
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_drop = nn.Dropout(p=0.0)

        # 构建每个Swin Transformer Block
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = nn.ModuleList([nn.Sequential(
                nn.LayerNorm(self.num_features[i_layer]),
                nn.Linear(self.num_features[i_layer], self.num_features[i_layer] * 4),
                nn.GELU(),
                nn.Linear(self.num_features[i_layer] * 4, self.num_features[i_layer])
            ) for _ in range(depths[i_layer])])
            self.layers.append(layer)

        # 构建分类头
        self.norm = nn.LayerNorm(self.num_features[-1])
        self.head = nn.Linear(self.num_features[-1], num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, N, C)

        x = self.pos_drop(x)

        for layer in self.layers:
            for block in layer:
                x = block(x) + x  # 残差连接

        x = self.norm(x.mean(dim=1))  # 全局平均池化
        x = self.head(x)
        return x

def download_pretrained_weights(model_name, model_url, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    file_name = os.path.join(save_dir, f"{model_name}.pth")
    if not os.path.exists(file_name):
        state_dict = load_state_dict_from_url(model_url, progress=True)
        torch.save(state_dict, file_name)
    else:
        print(f"{file_name} already exists.")
    return file_name

def swin_t(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = SwinTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

def swin_s(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = SwinTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

def swin_b(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = SwinTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

def swin_v2_b(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = SwinTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

if __name__ == "__main__":
    save_directory = "/root/autodl-tmp/bankuais/models/swin_t"  # 将此路径替换为你想要的目录路径

    swin_t_weights = download_pretrained_weights('swin_t', model_urls['swin_t'], save_directory)
   


    print("Swin-T weights saved to:", swin_t_weights)



 
