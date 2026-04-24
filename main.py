import os
import torch
import numpy as np
import argparse
import json
from datetime import datetime

from src.config.config import Config
from src.data.dataloader import get_dataloader, inverse_normalize
from src.models.unet import UNet
from src.models.ddpm import DDPM
from src.utils.visualization import save_images, create_animation, plot_diffusion_process
from src.utils.evaluation import evaluate_images, simple_evaluation
from train import train as train_model

def train(args):
    print("=" * 50)
    print("Training Mode")
    print("=" * 50)
    
    config = Config(dataset=args.dataset)
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.lr = args.lr
    config.timesteps = args.timesteps
    config.model_channels = args.model_channels
    config.num_res_blocks = args.num_res_blocks
    config.sample_num = args.sample_num
    config.save_freq = args.save_freq
    config.log_freq = args.log_freq
    
    print(f"Dataset: {args.dataset}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Model channels: {args.model_channels}")
    print(f"Number of residual blocks: {args.num_res_blocks}")
    print(f"Device: {config.device}")
    print("=" * 50)
    
    train_model(config)

def generate(args):
    print("=" * 50)
    print("Generation Mode")
    print("=" * 50)
    
    config = Config(dataset=args.dataset)
    config.timesteps = args.timesteps
    config.model_channels = args.model_channels
    config.num_res_blocks = args.num_res_blocks
    
    device = config.device
    print(f"Using device: {device}")
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    print("Loading model...")
    unet = UNet(config).to(device)
    ddpm = DDPM(unet, config).to(device)
    
    checkpoint = torch.load(args.model_path, map_location=device)
    ddpm.load_state_dict(checkpoint['model_state_dict'])
    ddpm.eval()
    
    print(f"Model loaded from epoch {checkpoint['epoch'] + 1} with loss {checkpoint['loss']:.4f}")
    
    os.makedirs(config.image_dir, exist_ok=True)
    os.makedirs(config.animation_dir, exist_ok=True)
    
    results = {}
    
    print(f"Generating {args.num_samples} samples...")
    with torch.no_grad():
        if args.save_animation:
            print("Generating samples with all steps for animation...")
            all_steps = ddpm.sample(
                image_size=config.image_size,
                batch_size=args.animation_samples,
                channels=config.channels,
                return_all_steps=True
            )
            
            samples_final = all_steps[-1]
            samples_final = inverse_normalize(samples_final, config.dataset)
            if isinstance(samples_final, np.ndarray):
                samples_final = np.clip(samples_final, 0, 1)
            else:
                samples_final = samples_final.clamp(0, 1).cpu().numpy()
            
            animation_image_path = os.path.join(config.image_dir, 'generated_samples_animation.png')
            save_images(samples_final, animation_image_path, dataset=config.dataset)
            results['animation_samples_image'] = animation_image_path
            
            animation_paths = []
            for i in range(args.animation_samples):
                animation_path = os.path.join(config.animation_dir, f'diffusion_process_sample_{i}.gif')
                create_animation(
                    all_steps,
                    animation_path,
                    dataset=config.dataset,
                    sample_idx=i,
                    interval=50
                )
                animation_paths.append(animation_path)
            results['animation_paths'] = animation_paths
        
        print("Generating more samples...")
        samples = ddpm.sample(
            image_size=config.image_size,
            batch_size=args.num_samples,
            channels=config.channels,
            return_all_steps=False
        )
        
        samples = inverse_normalize(samples, config.dataset)
        if isinstance(samples, np.ndarray):
            samples = np.clip(samples, 0, 1)
        else:
            samples = samples.clamp(0, 1).cpu().numpy()
        
        samples_image_path = os.path.join(config.image_dir, 'generated_samples.png')
        save_images(samples, samples_image_path, dataset=config.dataset)
        results['samples_image'] = samples_image_path
        results['generated_samples'] = samples
    
    if args.evaluate:
        print("Evaluating generated images...")
        if args.real_images_path and os.path.exists(args.real_images_path):
            print(f"Loading real images from {args.real_images_path}...")
            real_images = torch.load(args.real_images_path)
            eval_results = evaluate_images(results['generated_samples'], real_images, device=device)
        else:
            print("No real images provided, calculating Inception Score only...")
            eval_results = evaluate_images(results['generated_samples'], device=device)
        
        results['evaluation'] = eval_results
        
        eval_path = os.path.join(config.output_dir, 'evaluation_results.json')
        with open(eval_path, 'w') as f:
            json.dump({k: float(v) if isinstance(v, (int, float)) else v for k, v in eval_results.items()}, f, indent=2)
        print(f"Evaluation results saved to {eval_path}")
    
    print("=" * 50)
    print("Generation completed!")
    print(f"Images saved to {config.image_dir}")
    if args.save_animation:
        print(f"Animations saved to {config.animation_dir}")
    print("=" * 50)
    
    return results

def visualize(args):
    print("=" * 50)
    print("Visualization Mode")
    print("=" * 50)
    
    config = Config(dataset=args.dataset)
    config.timesteps = args.timesteps
    config.model_channels = args.model_channels
    config.num_res_blocks = args.num_res_blocks
    
    device = config.device
    print(f"Using device: {device}")
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    print("Loading model...")
    unet = UNet(config).to(device)
    ddpm = DDPM(unet, config).to(device)
    
    checkpoint = torch.load(args.model_path, map_location=device)
    ddpm.load_state_dict(checkpoint['model_state_dict'])
    ddpm.eval()
    
    print("Loading dataset...")
    dataloader = get_dataloader(config, train=False)
    original_images, _ = next(iter(dataloader))
    original_images = original_images[:5].to(device)
    
    print("Visualizing diffusion process...")
    os.makedirs(config.image_dir, exist_ok=True)
    
    with torch.no_grad():
        t = torch.randint(0, config.timesteps, (original_images.shape[0],), device=device).long()
        noisy_images, _ = ddpm.forward_diffusion_sample(original_images, t)
        
        reconstructed = ddpm.sample(
            image_size=config.image_size,
            batch_size=original_images.shape[0],
            channels=config.channels,
            return_all_steps=False
        )
        
        comparison_path = os.path.join(config.image_dir, 'diffusion_process_comparison.png')
        plot_diffusion_process(
            original_images,
            noisy_images,
            reconstructed,
            comparison_path,
            dataset=config.dataset
        )
    
    print("=" * 50)
    print("Visualization completed!")
    print(f"Comparison image saved to {comparison_path}")
    print("=" * 50)

def main():
    parser = argparse.ArgumentParser(description='DDPM Image Generation with PyTorch')
    subparsers = parser.add_subparsers(dest='mode', help='Operation mode')
    
    train_parser = subparsers.add_parser('train', help='Train the DDPM model')
    train_parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'],
                              help='Dataset to use (mnist or cifar10)')
    train_parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    train_parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    train_parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    train_parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    train_parser.add_argument('--model_channels', type=int, default=128, help='Number of channels in model')
    train_parser.add_argument('--num_res_blocks', type=int, default=2, help='Number of residual blocks')
    train_parser.add_argument('--sample_num', type=int, default=64, help='Number of samples to generate during training')
    train_parser.add_argument('--save_freq', type=int, default=5, help='Save model every N epochs')
    train_parser.add_argument('--log_freq', type=int, default=100, help='Log every N steps')
    
    generate_parser = subparsers.add_parser('generate', help='Generate images using trained model')
    generate_parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'],
                                 help='Dataset to use (mnist or cifar10)')
    generate_parser.add_argument('--model_path', type=str, required=True,
                                 help='Path to trained model checkpoint')
    generate_parser.add_argument('--num_samples', type=int, default=64,
                                 help='Number of samples to generate')
    generate_parser.add_argument('--timesteps', type=int, default=1000,
                                 help='Number of diffusion timesteps')
    generate_parser.add_argument('--model_channels', type=int, default=128,
                                 help='Number of channels in model')
    generate_parser.add_argument('--num_res_blocks', type=int, default=2,
                                 help='Number of residual blocks')
    generate_parser.add_argument('--no_animation', action='store_true',
                                 help='Disable animation generation')
    generate_parser.add_argument('--animation_samples', type=int, default=4,
                                 help='Number of samples to generate animation for')
    generate_parser.add_argument('--evaluate', action='store_true',
                                 help='Evaluate generated images')
    generate_parser.add_argument('--real_images_path', type=str, default=None,
                                 help='Path to real images for FID calculation')
    
    visualize_parser = subparsers.add_parser('visualize', help='Visualize diffusion process')
    visualize_parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'],
                                  help='Dataset to use (mnist or cifar10)')
    visualize_parser.add_argument('--model_path', type=str, required=True,
                                  help='Path to trained model checkpoint')
    visualize_parser.add_argument('--timesteps', type=int, default=1000,
                                  help='Number of diffusion timesteps')
    visualize_parser.add_argument('--model_channels', type=int, default=128,
                                  help='Number of channels in model')
    visualize_parser.add_argument('--num_res_blocks', type=int, default=2,
                                  help='Number of residual blocks')
    
    args = parser.parse_args()
    
    if args.mode is None:
        parser.print_help()
        return
    
    print("\n" + "=" * 50)
    print(f"DDPM Image Generation - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50 + "\n")
    
    if args.mode == 'train':
        train(args)
    elif args.mode == 'generate':
        args.save_animation = not args.no_animation
        generate(args)
    elif args.mode == 'visualize':
        visualize(args)

if __name__ == '__main__':
    main()
