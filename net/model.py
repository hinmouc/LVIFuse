# -*-coding:utf-8 -*-

# File       : model.py
# Author     : hingmauc
# Time       : 2024/09/01 18:40
# Description：

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath
from einops import rearrange


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # work with diff dim tensors, not just 2D ConvNets
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + \
                    torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


import numbers
## Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,
                              stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


from wavelet import SSL
class DualPathAttention_Wave(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(DualPathAttention_Wave, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.query = SSL(dim).to(device)
        self.weights_query = nn.Parameter(torch.randn(2))
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()
        self.weights = nn.Parameter(torch.randn(2))

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        ssl_query = self.query(x)
        ssl_query = rearrange(ssl_query, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        adapted_weights = F.softmax(self.weights_query, dim=0)
        q = adapted_weights[0] * q + adapted_weights[1] * ssl_query

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        attn_softmax = (q @ k.transpose(-2, -1)) * self.temperature
        attn_softmax = attn_softmax.softmax(dim=-1)
        attn_relu = self.relu(q @ k.transpose(-2, -1)) ** 2
        adapted_weights = F.softmax(self.weights, dim=0)
        attn_combined  = adapted_weights[0] * attn_softmax + adapted_weights[1] * attn_relu
        out = (attn_combined  @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


class Dual_CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Dual_CrossAttentionFusion, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.query_visible = SSL(dim).to(device)
        self.query_infrared = SSL(dim).to(device)

        self.qkv_visible = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_infrared = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)

        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        self.weights_query_vi = nn.Parameter(torch.tensor([0.0, 0.0]))
        self.weights_query_ir = nn.Parameter(torch.tensor([0.0, 0.0]))

        self.relu = nn.ReLU()
        self.weights_dual_vi = nn.Parameter(torch.tensor([0.0, 0.0]))
        self.weights_dual_ir = nn.Parameter(torch.tensor([0.0, 0.0]))

    def forward(self, x_visible, x_infrared):
        b, c, h, w = x_visible.shape

        Q_dwt_visible = self.query_visible(x_visible)
        Q_dwt_infrared = self.query_infrared(x_infrared)

        q_visible, k_visible, v_visible = self.qkv_visible(x_visible).chunk(3, dim=1)
        q_infrared, k_infrared, v_infrared = self.qkv_infrared(x_infrared).chunk(3, dim=1)

        adapted_weights_visible = F.softmax(self.weights_query_vi, dim=0)
        Q_final_visible = adapted_weights_visible[0] * Q_dwt_visible + adapted_weights_visible[1] * q_visible

        adapted_weights_infrared = F.softmax(self.weights_query_ir, dim=0)
        Q_final_infrared = adapted_weights_infrared[0] * Q_dwt_infrared + adapted_weights_infrared[1] * q_infrared

        Q_final_visible = rearrange(Q_final_visible, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_infrared = rearrange(k_infrared, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_infrared = rearrange(v_infrared, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        Q_final_infrared = rearrange(Q_final_infrared, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_visible = rearrange(k_visible, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_visible = rearrange(v_visible, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        Q_final_visible = F.normalize(Q_final_visible, dim=-1)
        k_infrared = F.normalize(k_infrared, dim=-1)
        Q_final_infrared = F.normalize(Q_final_infrared, dim=-1)
        k_visible = F.normalize(k_visible, dim=-1)

        attn_visible_to_infrared = (Q_final_visible @ k_infrared.transpose(-2, -1)) * self.temperature
        attn_visible_to_infrared = attn_visible_to_infrared.softmax(dim=-1)

        attn_infrared_to_visible = (Q_final_infrared @ k_visible.transpose(-2, -1)) * self.temperature
        attn_infrared_to_visible = attn_infrared_to_visible.softmax(dim=-1)

        attn_vi_relu = self.relu(Q_final_visible @ k_infrared.transpose(-2, -1))**2
        adapted_dual_vi_weight = F.softmax(self.weights_dual_vi, dim=0)
        attn_visible_to_infrared  = adapted_dual_vi_weight[0] * attn_visible_to_infrared + adapted_dual_vi_weight[1] * attn_vi_relu

        attn_ir_relu = self.relu(Q_final_infrared @ k_visible.transpose(-2, -1))**2
        adapted_dual_ir_weight = F.softmax(self.weights_dual_ir, dim=0)
        attn_infrared_to_visible = adapted_dual_ir_weight[0] * attn_infrared_to_visible + adapted_dual_ir_weight[1] * attn_ir_relu

        out_visible = attn_visible_to_infrared @ v_infrared
        out_infrared = attn_infrared_to_visible @ v_visible

        out_visible = rearrange(out_visible, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out_infrared = rearrange(out_infrared, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out_visible = self.project_out(out_visible)
        out_infrared = self.project_out(out_infrared)

        return out_visible + out_infrared


class FDFN(nn.Module):
    def __init__(self, dim=32, hidden_dim=128):
        super(FDFN, self).__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.dim_conv = self.dim // 4
        self.dim_untouched = self.dim - self.dim_conv
        self.project_in = nn.Conv2d(dim, hidden_dim * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim,  kernel_size=3,
                                stride=1, padding=1,groups=hidden_dim,bias=False)
        self.partial_conv3 = nn.Conv2d(self.dim_conv, self.dim_conv, 3, 1, 1, bias=False)
        self.project_out = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.dim_conv, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        x = torch.cat((x1, x2), 1)

        x = self.project_in(x)

        x1, x2 = x.chunk(2, dim=1)
        x1 = self.dwconv(x1)
        x = F.gelu(x1) * x2

        x = self.project_out(x)
        return x


class TransformerBlock_Dual_Wave(nn.Module):
    def __init__(self, dim,
                 num_heads=8,
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(TransformerBlock_Dual_Wave, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = DualPathAttention_Wave(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FDFN(dim, int(dim * ffn_expansion_factor))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerBlock_WaveFusion(nn.Module):
    def __init__(self, dim,
                 num_heads=8,
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(TransformerBlock_WaveFusion, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Dual_CrossAttentionFusion(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FDFN(dim, int(dim * ffn_expansion_factor))

    def forward(self, x_visible, x_infrared):
        fusion_feature = self.norm1(x_visible+x_infrared)
        x = fusion_feature + self.attn(x_visible, x_infrared)
        x = x + self.ffn(self.norm2(x))
        return x


class Encoder(nn.Module):
    def __init__(self,
                 inp_channels=1,
                 out_channels=1,
                 dim=64,
                 num_blocks=[4, 4],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):
        super(Encoder, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.ast_layer = nn.Sequential(
            *[TransformerBlock_Dual_Wave(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        feature = self.ast_layer(inp_enc_level1)

        return feature


class WaveFusion(nn.Module):
    def __init__(self,
                 dim=64,
                 in_channels=64,
                 num_blocks=[2, 4],
                 num_heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias'
                 ):
        super(WaveFusion, self).__init__()

        self.cross_fusion = TransformerBlock_WaveFusion(dim=dim, num_heads=num_heads[0],
                                                        ffn_expansion_factor=ffn_expansion_factor,
                                                        bias=bias, LayerNorm_type=LayerNorm_type).to(device)

    def forward(self, feature_VI, feature_IR):
        fusion_feature = self.cross_fusion(feature_VI, feature_IR)

        return fusion_feature


class Decoder(nn.Module):
    def __init__(self,
                 inp_channels=1,
                 out_channels=1,
                 dim=64,
                 num_blocks=[4, 4],
                 heads=[8, 8, 8],
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):

        super(Decoder, self).__init__()
        self.encoder_level2 = nn.Sequential(
            *[TransformerBlock_Dual_Wave(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                                    bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim) // 2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim) // 2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias))
        self.sigmoid = nn.Sigmoid()

    def forward(self, inp_img, feature):
        # out_enc_level0 = self.reduce_channel(feature)
        out_enc_level0 = feature
        out_enc_level1 = self.encoder_level2(out_enc_level0)
        if inp_img is not None:
            out_enc_level1 = self.output(out_enc_level1) + inp_img
        else:
            out_enc_level1 = self.output(out_enc_level1)
        return self.sigmoid(out_enc_level1), out_enc_level0


if __name__ == '__main__':
    B, C, H, W = 3, 32, 64, 64
    num_heads = 8
    ffn_expansion_factor = 2
    bias = False
    LayerNorm_type = 'BiasFree'

    transformer_block = TransformerBlock_Dual_Wave(C, num_heads, ffn_expansion_factor, bias, LayerNorm_type).to(device)
    input_tensor = torch.randn(B, C, H, W).to(device)

    output_tensor = transformer_block(input_tensor)

    print("Input shape: ", input_tensor.shape)
    print("Output shape: ", output_tensor.shape)