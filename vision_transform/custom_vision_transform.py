import os
import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

# 定义模型的URL
model_urls = {
    'vit_b_16': 'https://download.pytorch.org/models/vit_b_16-c867db91.pth',


}

class PatchEmbed(nn.Module):
    """ 2D Image to Patch Embedding """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)  # (B, C, H, W) -> (B, N, C)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = nn.Identity() if drop_path == 0. else nn.Dropout(drop_path)
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4., qkv_bias=False, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return self.head(x[:, 0])

def download_pretrained_weights(model_name, model_url, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    file_name = os.path.join(save_dir, f"{model_name}.pth")
    if not os.path.exists(file_name):
        state_dict = load_state_dict_from_url(model_url, progress=True)
        torch.save(state_dict, file_name)
    else:
        print(f"{file_name} already exists.")
    return file_name

def vit_b_16(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = VisionTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

def vit_b_32(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = VisionTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

def vit_l_16(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = VisionTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

def vit_l_32(pretrained=False, progress=True, pretrained_weights_path=None, **kwargs):
    model = VisionTransformer(**kwargs)
    if pretrained and pretrained_weights_path:
        state_dict = torch.load(pretrained_weights_path)
        model.load_state_dict(state_dict, strict=False)
    return model

if __name__ == "__main__":
    save_directory = "/root/autodl-tmp/bankuais/models/vit_b_16"  # 将此路径替换为你想要的目录路径
    
    vit_b_16_weights = download_pretrained_weights('vit_b_16', model_urls['vit_b_16'], save_directory)
    
    print("ViT-B/16 weights saved to:", vit_b_16_weights)
   


 
