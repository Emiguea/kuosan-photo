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
    def __init__(self, in_ch, out_ch, time_emb_dim, groups=8):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )
        
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    
    def forward(self, x, t):
        h = self.norm1(self.conv1(x))
        h = F.silu(h)
        
        time_emb = self.time_mlp(t)[:, :, None, None]
        h = h + time_emb
        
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

class UNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.channels = config.channels
        self.model_channels = config.model_channels
        self.channel_mults = config.channel_mults
        self.num_res_blocks = config.num_res_blocks
        self.attention_resolutions = config.attention_resolutions
        self.dropout = config.dropout
        
        time_emb_dim = self.model_channels * 4
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.model_channels),
            nn.Linear(self.model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        ch = self.model_channels
        self.init_conv = nn.Conv2d(self.channels, ch, 3, padding=1)
        
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        
        num_resolutions = len(self.channel_mults)
        all_channels = [ch]
        ds = 1
        
        for i, mult in enumerate(self.channel_mults):
            for _ in range(self.num_res_blocks):
                layers = [Block(ch, self.model_channels * mult, time_emb_dim)]
                ch = self.model_channels * mult
                all_channels.append(ch)
                
                if ds in self.attention_resolutions:
                    layers.append(Attention(ch))
                
                self.downs.append(nn.ModuleList(layers))
            
            if i != num_resolutions - 1:
                self.downs.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                all_channels.append(ch)
                ds *= 2
        
        mid_channels = self.model_channels * self.channel_mults[-1]
        self.mid_block1 = Block(ch, mid_channels, time_emb_dim)
        self.mid_attn = Attention(mid_channels)
        self.mid_block2 = Block(mid_channels, mid_channels, time_emb_dim)
        
        for i, mult in enumerate(reversed(self.channel_mults)):
            for _ in range(self.num_res_blocks + 1):
                concat_channels = all_channels.pop() + ch
                layers = [Block(concat_channels, self.model_channels * mult, time_emb_dim)]
                ch = self.model_channels * mult
                
                if ds in self.attention_resolutions:
                    layers.append(Attention(ch))
                
                self.ups.append(nn.ModuleList(layers))
            
            if i != num_resolutions - 1:
                self.ups.append(nn.ModuleList([
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(ch, ch, 3, padding=1)
                ]))
                ds //= 2
        
        self.final_conv = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, self.channels, 3, padding=1)
        )
    
    def _interpolate_like(self, x, target):
        if x.shape[2:] == target.shape[2:]:
            return x
        return F.interpolate(x, size=target.shape[2:], mode='nearest')
    
    def forward(self, x, time):
        t = self.time_mlp(time)
        
        x = self.init_conv(x)
        r = x.clone()
        
        h = []
        
        for layers in self.downs:
            for layer in layers:
                if isinstance(layer, Block):
                    x = layer(x, t)
                elif isinstance(layer, Attention):
                    x = layer(x)
                else:
                    h.append(x)
                    x = layer(x)
        
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)
        
        for layers in self.ups:
            for layer in layers:
                if isinstance(layer, Block):
                    if len(h) > 0:
                        skip = h.pop()
                        x = self._interpolate_like(x, skip)
                        x = torch.cat((x, skip), dim=1)
                    x = layer(x, t)
                elif isinstance(layer, Attention):
                    x = layer(x)
                else:
                    x = layers[0](x)
                    x = layers[1](x)
                    break
        
        return self.final_conv(x)
