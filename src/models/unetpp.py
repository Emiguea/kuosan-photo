import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, groups=8, dropout=0.0):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )
        
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x, t):
        h = self.norm1(self.conv1(x))
        h = F.silu(h)
        
        time_emb = self.time_mlp(t)[:, :, None, None]
        h = h + time_emb
        
        h = self.dropout(h)
        
        h = self.norm2(self.conv2(h))
        h = F.silu(h)
        
        return h + self.res_conv(x)

class Attention(nn.Module):
    def __init__(self, channels, num_heads=4, head_dim=32):
        super().__init__()
        self.scale = head_dim ** -0.5
        self.heads = num_heads
        hidden_dim = head_dim * num_heads
        
        self.to_qkv = nn.Conv2d(channels, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, channels, 1)
    
    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: t.reshape(b, self.heads, -1, h * w), qkv)
        
        q = q * self.scale
        sim = torch.einsum('b h d i, b h d j -> b h i j', q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)
        
        out = torch.einsum('b h i j, b h d j -> b h i d', attn, v)
        out = out.reshape(b, -1, h, w)
        return self.to_out(out) + x

class NestedUNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.channels = config.channels
        self.model_channels = config.model_channels
        self.channel_mults = config.channel_mults
        self.num_res_blocks = config.num_res_blocks
        self.attention_resolutions = config.attention_resolutions
        self.dropout = config.dropout
        self.use_deep_supervision = getattr(config, 'use_deep_supervision', False)
        
        time_emb_dim = self.model_channels * 4
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.model_channels),
            nn.Linear(self.model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        ch = self.model_channels
        self.init_conv = nn.Conv2d(self.channels, ch, 3, padding=1)
        
        num_resolutions = len(self.channel_mults)
        self.num_resolutions = num_resolutions
        
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        self.nested_convs = nn.ModuleList([])
        
        all_channels = [ch]
        ds = 1
        
        for i, mult in enumerate(self.channel_mults):
            resolution_layers = nn.ModuleList([])
            for _ in range(self.num_res_blocks):
                layers = [Block(ch, self.model_channels * mult, time_emb_dim, dropout=self.dropout)]
                ch = self.model_channels * mult
                all_channels.append(ch)
                
                if ds in self.attention_resolutions:
                    layers.append(Attention(ch))
                
                resolution_layers.append(nn.ModuleList(layers))
            
            self.downs.append(resolution_layers)
            
            if i != num_resolutions - 1:
                self.downs.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                all_channels.append(ch)
                ds *= 2
        
        mid_channels = self.model_channels * self.channel_mults[-1]
        self.mid_block1 = Block(ch, mid_channels, time_emb_dim, dropout=self.dropout)
        self.mid_attn = Attention(mid_channels)
        self.mid_block2 = Block(mid_channels, mid_channels, time_emb_dim, dropout=self.dropout)
        
        self.skip_channels = []
        for i, mult in enumerate(reversed(self.channel_mults)):
            resolution_layers = nn.ModuleList([])
            nested_resolution = nn.ModuleList([])
            
            for j in range(self.num_res_blocks + 1):
                if i == 0:
                    concat_channels = all_channels.pop() + ch
                else:
                    concat_channels = ch + ch
                
                layers = [Block(concat_channels, self.model_channels * mult, time_emb_dim, dropout=self.dropout)]
                ch = self.model_channels * mult
                
                if ds in self.attention_resolutions:
                    layers.append(Attention(ch))
                
                resolution_layers.append(nn.ModuleList(layers))
                
                if j < self.num_res_blocks:
                    nested_conv = Block(ch, ch, time_emb_dim, dropout=self.dropout)
                    nested_resolution.append(nested_conv)
            
            self.ups.append(resolution_layers)
            if len(nested_resolution) > 0:
                self.nested_convs.append(nested_resolution)
            
            if i != num_resolutions - 1:
                self.ups.append(nn.ModuleList([
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(ch, ch, 3, padding=1)
                ]))
                ds //= 2
        
        if self.use_deep_supervision:
            self.deep_supervision_heads = nn.ModuleList([
                nn.Sequential(
                    nn.GroupNorm(8, self.model_channels * mult),
                    nn.SiLU(),
                    nn.Conv2d(self.model_channels * mult, self.channels, 3, padding=1)
                ) for mult in reversed(self.channel_mults[:-1])
            ])
        else:
            self.deep_supervision_heads = None
        
        self.final_conv = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, self.channels, 3, padding=1)
        )
    
    def forward(self, x, time):
        t = self.time_mlp(time)
        
        x = self.init_conv(x)
        
        h_skips = []
        nested_outputs = []
        
        current_h = x
        for i, layers in enumerate(self.downs):
            if isinstance(layers[0], nn.Conv2d) and layers[0].stride == (2, 2):
                h_skips.append(current_h)
                current_h = layers[0](current_h)
            else:
                for layer in layers:
                    if isinstance(layer[0], Block):
                        current_h = layer[0](current_h, t)
                        if len(layer) > 1 and isinstance(layer[1], Attention):
                            current_h = layer[1](current_h)
        
        current_h = self.mid_block1(current_h, t)
        current_h = self.mid_attn(current_h)
        current_h = self.mid_block2(current_h, t)
        
        ups_idx = 0
        nested_idx = 0
        
        for i, layers in enumerate(self.ups):
            if isinstance(layers[0], nn.Upsample):
                current_h = layers[0](current_h)
                current_h = layers[1](current_h)
            else:
                for j, layer in enumerate(layers):
                    if isinstance(layer[0], Block):
                        if len(h_skips) > 0:
                            skip = h_skips.pop()
                            if current_h.shape != skip.shape:
                                if current_h.shape[2:] != skip.shape[2:]:
                                    current_h = F.interpolate(current_h, size=skip.shape[2:], mode='nearest')
                            current_h = torch.cat((current_h, skip), dim=1)
                        current_h = layer[0](current_h, t)
                        if len(layer) > 1 and isinstance(layer[1], Attention):
                            current_h = layer[1](current_h)
        
        return self.final_conv(current_h)


class UNetPlusPlus(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.channels = config.channels
        self.model_channels = config.model_channels
        self.channel_mults = config.channel_mults
        self.num_res_blocks = config.num_res_blocks
        self.attention_resolutions = config.attention_resolutions
        self.dropout = config.dropout
        self.use_deep_supervision = getattr(config, 'use_deep_supervision', False)
        
        time_emb_dim = self.model_channels * 4
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.model_channels),
            nn.Linear(self.model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        nb_filter = [self.model_channels * m for m in self.channel_mults]
        self.nb_filter = nb_filter
        
        self.init_conv = nn.Conv2d(self.channels, nb_filter[0], 3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        self.conv0_0 = self._make_block(nb_filter[0], nb_filter[0], time_emb_dim)
        self.conv1_0 = self._make_block(nb_filter[0], nb_filter[1], time_emb_dim)
        self.conv2_0 = self._make_block(nb_filter[1], nb_filter[2], time_emb_dim)
        self.conv3_0 = self._make_block(nb_filter[2], nb_filter[3], time_emb_dim)
        
        self.conv0_1 = self._make_block(nb_filter[0] + nb_filter[1], nb_filter[0], time_emb_dim)
        self.conv1_1 = self._make_block(nb_filter[1] + nb_filter[2], nb_filter[1], time_emb_dim)
        self.conv2_1 = self._make_block(nb_filter[2] + nb_filter[3], nb_filter[2], time_emb_dim)
        
        self.conv0_2 = self._make_block(nb_filter[0] * 2 + nb_filter[1], nb_filter[0], time_emb_dim)
        self.conv1_2 = self._make_block(nb_filter[1] * 2 + nb_filter[2], nb_filter[1], time_emb_dim)
        
        self.conv0_3 = self._make_block(nb_filter[0] * 3 + nb_filter[1], nb_filter[0], time_emb_dim)
        
        if 16 in self.attention_resolutions:
            self.attn3_0 = Attention(nb_filter[3])
            self.attn2_1 = Attention(nb_filter[2])
            self.attn1_2 = Attention(nb_filter[1])
        else:
            self.attn3_0 = None
            self.attn2_1 = None
            self.attn1_2 = None
        
        if self.use_deep_supervision:
            self.final1 = nn.Sequential(
                nn.GroupNorm(8, nb_filter[0]),
                nn.SiLU(),
                nn.Conv2d(nb_filter[0], self.channels, 3, padding=1)
            )
            self.final2 = nn.Sequential(
                nn.GroupNorm(8, nb_filter[0]),
                nn.SiLU(),
                nn.Conv2d(nb_filter[0], self.channels, 3, padding=1)
            )
            self.final3 = nn.Sequential(
                nn.GroupNorm(8, nb_filter[0]),
                nn.SiLU(),
                nn.Conv2d(nb_filter[0], self.channels, 3, padding=1)
            )
        else:
            self.final = nn.Sequential(
                nn.GroupNorm(8, nb_filter[0]),
                nn.SiLU(),
                nn.Conv2d(nb_filter[0], self.channels, 3, padding=1)
            )
    
    def _make_block(self, in_ch, out_ch, time_emb_dim):
        return Block(in_ch, out_ch, time_emb_dim, dropout=self.dropout)
    
    def _upsample_to(self, x, target_size):
        if x.shape[2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=True)
    
    def forward(self, x, time):
        t = self.time_mlp(time)
        
        x = self.init_conv(x)
        
        x0_0 = self.conv0_0(x, t)
        x1_0 = self.conv1_0(self.pool(x0_0), t)
        up_x1_0 = self._upsample_to(x1_0, x0_0.shape[2:])
        x0_1 = self.conv0_1(torch.cat([x0_0, up_x1_0], 1), t)
        
        x2_0 = self.conv2_0(self.pool(x1_0), t)
        up_x2_0 = self._upsample_to(x2_0, x1_0.shape[2:])
        x1_1 = self.conv1_1(torch.cat([x1_0, up_x2_0], 1), t)
        up_x1_1 = self._upsample_to(x1_1, x0_0.shape[2:])
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, up_x1_1], 1), t)
        
        x3_0 = self.conv3_0(self.pool(x2_0), t)
        
        if self.attn3_0 is not None:
            x3_0 = self.attn3_0(x3_0)
        
        up_x3_0 = self._upsample_to(x3_0, x2_0.shape[2:])
        x2_1 = self.conv2_1(torch.cat([x2_0, up_x3_0], 1), t)
        
        if self.attn2_1 is not None:
            x2_1 = self.attn2_1(x2_1)
        
        up_x2_1 = self._upsample_to(x2_1, x1_0.shape[2:])
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, up_x2_1], 1), t)
        
        if self.attn1_2 is not None:
            x1_2 = self.attn1_2(x1_2)
        
        up_x1_2 = self._upsample_to(x1_2, x0_0.shape[2:])
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, up_x1_2], 1), t)
        
        if self.use_deep_supervision and self.training:
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            return output1, output2, output3
        else:
            return self.final(x0_3)
