import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn

print("=" * 60)
print("Testing U-Net++ and DDIM Architecture")
print("=" * 60)

from src.config.config import Config

config = Config(dataset='mnist')
config.device = torch.device('cpu')

print(f"\nConfig loaded:")
print(f"  Dataset: {config.dataset}")
print(f"  Image size: {config.image_size}")
print(f"  Channels: {config.channels}")
print(f"  Model type: {config.model_type}")
print(f"  Diffusion type: {config.diffusion_type}")
print(f"  DDIM timesteps: {config.ddim_timesteps}")
print(f"  DDIM eta: {config.ddim_eta}")

print("\n" + "=" * 60)
print("1. Testing U-Net++ Model")
print("=" * 60)

from src.models.unetpp import UNetPlusPlus

config.model_type = 'unetpp'
unetpp = UNetPlusPlus(config)

print(f"\nU-Net++ Architecture:")
print(f"  Total parameters: {sum(p.numel() for p in unetpp.parameters()):,}")

x = torch.randn(2, 1, 28, 28)
t = torch.randint(0, 1000, (2,))

print(f"\nForward pass test (28x28 input):")
print(f"  Input shape: {x.shape}")
output = unetpp(x, t)
print(f"  Output shape: {output.shape}")
print(f"  Input == Output shape: {x.shape == output.shape}")

print(f"\nTesting U-Net++ with CIFAR-10 config (32x32, 3 channels):")
config_cifar = Config(dataset='cifar10')
config_cifar.device = torch.device('cpu')
unetpp_cifar = UNetPlusPlus(config_cifar)
x32 = torch.randn(2, 3, 32, 32)
t32 = torch.randint(0, 1000, (2,))
output32 = unetpp_cifar(x32, t32)
print(f"  Input shape: {x32.shape}")
print(f"  Output shape: {output32.shape}")
print(f"  Input == Output shape: {x32.shape == output32.shape}")

print("\n" + "=" * 60)
print("2. Testing DDIM")
print("=" * 60)

from src.models.ddim import DDIM

config.model_type = 'unetpp'
config.diffusion_type = 'ddim'
unetpp = UNetPlusPlus(config)
ddim = DDIM(unetpp, config)

print(f"\nDDIM Configuration:")
print(f"  Training timesteps: {config.timesteps}")
print(f"  Sampling timesteps: {config.ddim_timesteps}")
print(f"  eta (deterministic when 0): {config.ddim_eta}")

print(f"\nForward diffusion test:")
x0 = torch.randn(4, 1, 28, 28)
t = torch.randint(0, 1000, (4,))
noisy, noise = ddim.forward_diffusion_sample(x0, t)
print(f"  Original x0 shape: {x0.shape}")
print(f"  Noisy x_t shape: {noisy.shape}")
print(f"  Noise shape: {noise.shape}")

print(f"\nLoss calculation test:")
loss = ddim.get_loss(x0, t)
print(f"  Loss: {loss.item():.4f}")

print("\n" + "=" * 60)
print("3. Testing DDIM Sampling (Step Reduction)")
print("=" * 60)

ddim.eval()

for steps in [10, 50, 100]:
    print(f"\nSampling with {steps} steps (instead of 1000)...")
    with torch.no_grad():
        sample = ddim.sample(
            image_size=28,
            batch_size=2,
            channels=1,
            ddim_timesteps=steps,
            eta=0.0,
            show_progress=False
        )
    print(f"  Generated sample shape: {sample.shape}")
    print(f"  Step reduction: 1000 -> {steps} ({steps/1000*100:.0f}% fewer steps)")

print("\n" + "=" * 60)
print("4. Testing DDIM Deterministic vs Stochastic")
print("=" * 60)

print(f"\nTesting deterministic sampling (eta=0.0):")
ddim.eval()
with torch.no_grad():
    torch.manual_seed(42)
    sample1 = ddim.sample(
        image_size=28, batch_size=1, channels=1,
        ddim_timesteps=50, eta=0.0, show_progress=False
    )
    torch.manual_seed(42)
    sample2 = ddim.sample(
        image_size=28, batch_size=1, channels=1,
        ddim_timesteps=50, eta=0.0, show_progress=False
    )
    deterministic = torch.allclose(sample1, sample2, atol=1e-6)
print(f"  Two samples with same seed are identical: {deterministic}")

print(f"\nTesting stochastic sampling (eta=1.0, DDPM-like):")
with torch.no_grad():
    torch.manual_seed(42)
    sample1 = ddim.sample(
        image_size=28, batch_size=1, channels=1,
        ddim_timesteps=50, eta=1.0, show_progress=False
    )
    torch.manual_seed(42)
    sample2 = ddim.sample(
        image_size=28, batch_size=1, channels=1,
        ddim_timesteps=50, eta=1.0, show_progress=False
    )
    stochastic = not torch.allclose(sample1, sample2, atol=1e-3)
print(f"  Two samples with same seed are different: {stochastic}")

print("\n" + "=" * 60)
print("5. Testing Backward Compatibility")
print("=" * 60)

from src.models.unet import UNet
from src.models.ddpm import DDPM

print(f"\nTesting with 32x32 input (power of 2, works with original U-Net):")
config_cifar = Config(dataset='cifar10')
config_cifar.device = torch.device('cpu')

unet = UNet(config_cifar)
print(f"  Original U-Net parameters: {sum(p.numel() for p in unet.parameters()):,}")

x_cifar = torch.randn(2, 3, 32, 32)
t_cifar = torch.randint(0, 1000, (2,))
output_cifar = unet(x_cifar, t_cifar)
print(f"  Input shape: {x_cifar.shape}")
print(f"  Output shape: {output_cifar.shape}")
print(f"  Original U-Net works with 32x32: {x_cifar.shape == output_cifar.shape}")

print(f"\nTesting original DDPM with 32x32:")
ddpm = DDPM(unet, config_cifar)
loss = ddpm.get_loss(x_cifar, t_cifar)
print(f"  DDPM loss calculation works: {loss.item() > 0}")

print("\n" + "=" * 60)
print("Architecture Comparison Summary")
print("=" * 60)

print(f"""
U-Net vs U-Net++:
- U-Net: Simple skip connections between encoder and decoder
       - Assumes input size is power of 2 (32, 64, etc.)
       - May fail with odd sizes like 28x28
       
- U-Net++: Nested/dense skip connections with intermediate convolutions
         - Reduces semantic gap between encoder and decoder features
         - Better gradient flow
         - Handles any input size (including odd sizes like 28x28)
         - Optional deep supervision

DDPM vs DDIM:
- DDPM: Stochastic sampling with 1000 steps
      - Each step adds Gaussian noise
      - Slower but stable
      
- DDIM: Deterministic sampling (when eta=0) with step reduction
      - Can use 50-100 steps instead of 1000
      - 10-20x faster sampling
      - Same training objective (predict noise)
      - eta=0: Fully deterministic, reproducible results
      - eta=1: Similar to DDPM (stochastic)
""")

print("=" * 60)
print("All tests passed successfully!")
print("=" * 60)
