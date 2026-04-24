import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch

from src.data.dataloader import inverse_normalize

def save_images(images, save_path, dataset='mnist', nrow=None):
    if isinstance(images, torch.Tensor):
        images = inverse_normalize(images, dataset)
        images = images.clamp(0, 1).cpu().numpy()
    
    if images.ndim == 4:
        images = images.transpose(0, 2, 3, 1)
    
    batch_size = images.shape[0]
    if nrow is None:
        nrow = int(np.ceil(np.sqrt(batch_size)))
    ncol = int(np.ceil(batch_size / nrow))
    
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2, nrow * 2))
    if nrow == 1 and ncol == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, ax in enumerate(axes):
        if i < batch_size:
            img = images[i]
            if img.shape[-1] == 1:
                ax.imshow(img.squeeze(), cmap='gray')
            else:
                ax.imshow(img)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved images to {save_path}")

def create_animation(all_steps, save_path, dataset='mnist', sample_idx=0, interval=50):
    if isinstance(all_steps, torch.Tensor):
        all_steps = all_steps.cpu().numpy()
    
    if all_steps.ndim == 5:
        all_steps = all_steps.transpose(0, 1, 3, 4, 2)
    elif all_steps.ndim == 4:
        all_steps = all_steps[:, np.newaxis, ...].transpose(0, 1, 3, 4, 2)
    
    sample = all_steps[:, sample_idx]
    
    min_val = sample.min()
    max_val = sample.max()
    sample = (sample - min_val) / (max_val - min_val + 1e-8)
    
    fig, ax = plt.subplots(figsize=(5, 5))
    
    if sample.shape[-1] == 1:
        im = ax.imshow(sample[0].squeeze(), cmap='gray', vmin=0, vmax=1)
    else:
        im = ax.imshow(sample[0], vmin=0, vmax=1)
    
    ax.axis('off')
    title = ax.set_title(f'Timestep: {len(sample)-1}')
    
    def update(frame):
        step = len(sample) - 1 - frame
        if sample.shape[-1] == 1:
            im.set_array(sample[step].squeeze())
        else:
            im.set_array(sample[step])
        title.set_text(f'Timestep: {step}')
        return [im, title]
    
    anim = FuncAnimation(
        fig, update, frames=len(sample), interval=interval, blit=True
    )
    
    anim.save(save_path, writer='pillow', fps=20)
    plt.close()
    print(f"Saved animation to {save_path}")

def plot_diffusion_process(original, noisy, reconstructed, save_path, dataset='mnist'):
    if isinstance(original, torch.Tensor):
        original = inverse_normalize(original, dataset)
        original = original.clamp(0, 1).cpu().numpy()
    
    if isinstance(noisy, torch.Tensor):
        noisy = noisy.cpu().numpy()
        min_val = noisy.min()
        max_val = noisy.max()
        noisy = (noisy - min_val) / (max_val - min_val + 1e-8)
    
    if isinstance(reconstructed, torch.Tensor):
        reconstructed = inverse_normalize(reconstructed, dataset)
        reconstructed = reconstructed.clamp(0, 1).cpu().numpy()
    
    if original.ndim == 4:
        original = original.transpose(0, 2, 3, 1)
    if noisy.ndim == 4:
        noisy = noisy.transpose(0, 2, 3, 1)
    if reconstructed.ndim == 4:
        reconstructed = reconstructed.transpose(0, 2, 3, 1)
    
    n_samples = min(original.shape[0], 5)
    
    fig, axes = plt.subplots(3, n_samples, figsize=(n_samples * 2, 6))
    
    for i in range(n_samples):
        if original.shape[-1] == 1:
            axes[0, i].imshow(original[i].squeeze(), cmap='gray')
            axes[1, i].imshow(noisy[i].squeeze(), cmap='gray')
            axes[2, i].imshow(reconstructed[i].squeeze(), cmap='gray')
        else:
            axes[0, i].imshow(original[i])
            axes[1, i].imshow(noisy[i])
            axes[2, i].imshow(reconstructed[i])
        
        axes[0, i].set_title('Original' if i == 0 else '')
        axes[1, i].set_title('Noisy' if i == 0 else '')
        axes[2, i].set_title('Reconstructed' if i == 0 else '')
        
        for j in range(3):
            axes[j, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved diffusion process visualization to {save_path}")
