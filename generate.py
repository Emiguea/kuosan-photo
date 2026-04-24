import os
import torch
import numpy as np
import argparse

from src.config.config import Config
from src.models.unet import UNet
from src.models.ddpm import DDPM
from src.utils.visualization import save_images, create_animation, plot_diffusion_process
from src.data.dataloader import inverse_normalize, get_dataloader

def generate_samples(config, model_path, num_samples=64, save_animation=True, animation_samples=4):
    device = config.device
    print(f"Using device: {device}")
    
    print("Loading model...")
    unet = UNet(config).to(device)
    ddpm = DDPM(unet, config).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    ddpm.load_state_dict(checkpoint['model_state_dict'])
    ddpm.eval()
    
    print(f"Model loaded from epoch {checkpoint['epoch'] + 1} with loss {checkpoint['loss']:.4f}")
    
    os.makedirs(config.image_dir, exist_ok=True)
    os.makedirs(config.animation_dir, exist_ok=True)
    
    print(f"Generating {num_samples} samples...")
    with torch.no_grad():
        if save_animation:
            print("Generating samples with all steps for animation...")
            all_steps = ddpm.sample(
                image_size=config.image_size,
                batch_size=animation_samples,
                channels=config.channels,
                return_all_steps=True
            )
            
            samples_final = all_steps[-1]
            samples_final = inverse_normalize(samples_final, config.dataset)
            if isinstance(samples_final, np.ndarray):
                samples_final = np.clip(samples_final, 0, 1)
            else:
                samples_final = samples_final.clamp(0, 1).cpu().numpy()
            
            save_images(
                samples_final,
                os.path.join(config.image_dir, 'generated_samples_animation.png'),
                dataset=config.dataset
            )
            
            for i in range(animation_samples):
                create_animation(
                    all_steps,
                    os.path.join(config.animation_dir, f'diffusion_process_sample_{i}.gif'),
                    dataset=config.dataset,
                    sample_idx=i,
                    interval=50
                )
        
        print("Generating more samples...")
        samples = ddpm.sample(
            image_size=config.image_size,
            batch_size=num_samples,
            channels=config.channels,
            return_all_steps=False
        )
        
        samples = inverse_normalize(samples, config.dataset)
        if isinstance(samples, np.ndarray):
            samples = np.clip(samples, 0, 1)
        else:
            samples = samples.clamp(0, 1).cpu().numpy()
        
        save_images(
            samples,
            os.path.join(config.image_dir, 'generated_samples.png'),
            dataset=config.dataset
        )
    
    print("Generation completed!")
    print(f"Images saved to {config.image_dir}")
    if save_animation:
        print(f"Animations saved to {config.animation_dir}")

def visualize_diffusion_process(config, model_path):
    device = config.device
    print(f"Using device: {device}")
    
    print("Loading model...")
    unet = UNet(config).to(device)
    ddpm = DDPM(unet, config).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    ddpm.load_state_dict(checkpoint['model_state_dict'])
    ddpm.eval()
    
    print("Loading dataset...")
    dataloader = get_dataloader(config, train=False)
    original_images, _ = next(iter(dataloader))
    original_images = original_images[:5].to(device)
    
    print("Visualizing diffusion process...")
    with torch.no_grad():
        t = torch.randint(0, config.timesteps, (original_images.shape[0],), device=device).long()
        noisy_images, _ = ddpm.forward_diffusion_sample(original_images, t)
        
        reconstructed = ddpm.sample(
            image_size=config.image_size,
            batch_size=original_images.shape[0],
            channels=config.channels,
            return_all_steps=False
        )
        
        plot_diffusion_process(
            original_images,
            noisy_images,
            reconstructed,
            os.path.join(config.image_dir, 'diffusion_process_comparison.png'),
            dataset=config.dataset
        )
    
    print("Diffusion process visualization completed!")
    print(f"Comparison image saved to {config.image_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate images using trained DDPM model')
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'],
                        help='Dataset to use (mnist or cifar10)')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--num_samples', type=int, default=64,
                        help='Number of samples to generate')
    parser.add_argument('--no_animation', action='store_true',
                        help='Disable animation generation')
    parser.add_argument('--animation_samples', type=int, default=4,
                        help='Number of samples to generate animation for')
    parser.add_argument('--visualize_diffusion', action='store_true',
                        help='Visualize diffusion process with real images')
    
    args = parser.parse_args()
    
    config = Config(dataset=args.dataset)
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    if args.visualize_diffusion:
        visualize_diffusion_process(config, args.model_path)
    else:
        generate_samples(
            config,
            args.model_path,
            num_samples=args.num_samples,
            save_animation=not args.no_animation,
            animation_samples=args.animation_samples
        )
