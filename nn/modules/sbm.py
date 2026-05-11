
import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticBottleneckModule(nn.Module):
    def __init__(self, dim, num_heads, mediator_num=128, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mediator_num = mediator_num
        self.scale = (dim // num_heads) ** -0.5
        self.norm = nn.BatchNorm2d(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.scale_convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, dim, kernel_size=1), nn.BatchNorm2d(dim), nn.SiLU()),
            nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim), nn.BatchNorm2d(dim), nn.SiLU()),
            nn.Sequential(nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim), nn.BatchNorm2d(dim), nn.SiLU()),
        ])
        self.scale_weights = nn.Parameter(torch.ones(len(self.scale_convs)))
        self.mediator_tokens = nn.Parameter(torch.randn(1, num_heads, mediator_num, dim // num_heads))
        nn.init.trunc_normal_(self.mediator_tokens, std=0.02)
        self.position_encoding = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.SiLU()
        )
        self.alpha = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        shortcut = x
        x_norm = self.norm(x)

        qkv = self.qkv(x_norm.flatten(2).transpose(1, 2))
        qkv = qkv.reshape(b, h * w, 3, c).permute(2, 0, 1, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q.reshape(b, h * w, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        k = k.reshape(b, h * w, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        v = v.reshape(b, h * w, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)

        multi_scale_features = [conv(x_norm) for conv in self.scale_convs]
        multi_scale_features = torch.stack(multi_scale_features, dim=0)
        
        scale_weights = torch.sigmoid(self.scale_weights).view(-1, 1, 1, 1, 1)
        fused_features = (multi_scale_features * scale_weights).sum(dim=0)

        pos_encoding = self.position_encoding(fused_features).flatten(2).transpose(1, 2)
        pos_encoding = pos_encoding.reshape(b, h * w, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        
        q = q + pos_encoding
        k = k + pos_encoding

        mediator_tokens = self.mediator_tokens.expand(b, -1, -1, -1)

        attn_1 = torch.einsum('bhmd,bhnd->bhmn', mediator_tokens, k) * self.scale
        attn_1 = F.softmax(attn_1, dim=-1)
        attn_1 = self.attn_drop(attn_1)
        global_v = torch.einsum('bhmn,bhnd->bhmd', attn_1, v) 

        attn_2 = torch.einsum('bhnd,bhmd->bhnm', q, mediator_tokens) * self.scale
        attn_2 = F.softmax(attn_2, dim=-1)
        attn_2 = self.attn_drop(attn_2)
        out = torch.einsum('bhnm,bhmd->bhnd', attn_2, global_v) 

        out = out.permute(0, 2, 1, 3).reshape(b, h * w, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        out = out.transpose(1, 2).reshape(b, c, h, w)

        gated_out = self.gate(fused_features) * out * self.alpha
        return shortcut + gated_out