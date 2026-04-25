import os
import torch
import numpy as np
import argparse
import json
from datetime import datetime

from src.config.config import Config
from src.data.dataloader import get_dataloader, inverse_normalize
from src.models.unet import UNet
from src.models.unetpp import UNetPlusPlus
from src.models.ddpm import DDPM
from src.models.ddim import DDIM
from src.utils.visualization import save_images, create_animation, plot_diffusion_process
from src.utils.evaluation import evaluate_images, simple_evaluation
from src.utils.ema import EMA
from train import train as train_model, get_model, get_diffusion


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
    
    config.noise_schedule = args.noise_schedule
    config.cosine_s = args.cosine_s
    
    config.lr_warmup_epochs = args.lr_warmup_epochs
    config.lr_min = args.lr_min
    
    config.use_ema = not args.no_ema
    config.ema_decay = args.ema_decay
    config.ema_update_every = args.ema_update_every
    config.ema_start_step = args.ema_start_step
    
    config.model_type = args.model_type
    config.use_deep_supervision = args.use_deep_supervision
    
    config.diffusion_type = args.diffusion_type
    config.ddim_timesteps = args.ddim_timesteps
    config.ddim_eta = args.ddim_eta
    
    print(f"Dataset: {args.dataset}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Model type: {args.model_type}")
    if args.model_type == 'unetpp':
        print(f"Use deep supervision: {args.use_deep_supervision}")
    print(f"Model channels: {args.model_channels}")
    print(f"Number of residual blocks: {args.num_res_blocks}")
    print(f"Diffusion type: {args.diffusion_type}")
    if args.diffusion_type == 'ddim':
        print(f"DDIM timesteps: {args.ddim_timesteps}")
        print(f"DDIM eta: {args.ddim_eta} (0.0 = deterministic)")
    print(f"Noise schedule: {args.noise_schedule}")
    if args.noise_schedule == 'cosine':
        print(f"Cosine schedule s: {args.cosine_s}")
    print(f"Learning rate warmup epochs: {args.lr_warmup_epochs}")
    print(f"Minimum learning rate: {args.lr_min}")
    print(f"Use EMA: {not args.no_ema}")
    if not args.no_ema:
        print(f"EMA decay: {args.ema_decay}")
        print(f"EMA update every: {args.ema_update_every}")
        print(f"EMA start step: {args.ema_start_step}")
    print(f"Device: {config.device}")
    print("=" * 50)
    
    train_model(config)


def generate(args):
    print("=" * 50)
    print("Generation Mode")
    print("=" * 50)
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    print("Loading checkpoint...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    
    saved_config = checkpoint.get('config', {})
    noise_schedule = saved_config.get('noise_schedule', 'linear')
    cosine_s = saved_config.get('cosine_s', 0.008)
    use_ema_saved = saved_config.get('use_ema', False)
    model_type = saved_config.get('model_type', 'unetpp')
    diffusion_type = saved_config.get('diffusion_type', 'ddim')
    use_deep_supervision = saved_config.get('use_deep_supervision', False)
    
    if args.model_type:
        model_type = args.model_type
    if args.diffusion_type:
        diffusion_type = args.diffusion_type
    
    print(f"Checkpoint model type: {saved_config.get('model_type', 'unknown')}")
    print(f"Checkpoint diffusion type: {saved_config.get('diffusion_type', 'unknown')}")
    print(f"Checkpoint noise schedule: {noise_schedule}")
    print(f"Checkpoint saved with EMA: {use_ema_saved}")
    print(f"Using model type: {model_type}")
    print(f"Using diffusion type: {diffusion_type}")
    
    config = Config(dataset=args.dataset)
    config.timesteps = args.timesteps
    config.model_channels = args.model_channels
    config.num_res_blocks = args.num_res_blocks
    config.noise_schedule = args.noise_schedule if args.noise_schedule else noise_schedule
    config.cosine_s = cosine_s
    config.model_type = model_type
    config.diffusion_type = diffusion_type
    config.use_deep_supervision = use_deep_supervision
    
    if args.ddim_timesteps:
        config.ddim_timesteps = args.ddim_timesteps
    else:
        config.ddim_timesteps = saved_config.get('ddim_timesteps', 50)
    
    if args.ddim_eta is not None:
        config.ddim_eta = args.ddim_eta
    else:
        config.ddim_eta = saved_config.get('ddim_eta', 0.0)
    
    print(f"Using noise schedule: {config.noise_schedule}")
    if diffusion_type == 'ddim':
        print(f"DDIM timesteps: {config.ddim_timesteps}")
        print(f"DDIM eta: {config.ddim_eta} (0.0 = deterministic)")
    
    device = config.device
    print(f"Using device: {device}")
    
    print("Initializing model...")
    unet = get_model(config).to(device)
    diffusion = get_diffusion(unet, config).to(device)
    
    use_ema = args.use_ema
    if use_ema and 'ema_state_dict' not in checkpoint:
        print("WARNING: EMA state not found in checkpoint, using regular weights instead")
        use_ema = False
    
    if use_ema:
        print("Loading EMA weights...")
        ema = EMA(diffusion, decay=args.ema_decay if args.ema_decay else 0.9999)
        ema.load_state_dict(checkpoint['ema_state_dict'])
        ema.ema_model.to(device)
    else:
        print("Loading regular model weights...")
        diffusion.load_state_dict(checkpoint['model_state_dict'])
    
    diffusion.eval()
    
    print(f"Model loaded from epoch {checkpoint['epoch'] + 1} with loss {checkpoint['loss']:.4f}")
    
    os.makedirs(config.image_dir, exist_ok=True)
    os.makedirs(config.animation_dir, exist_ok=True)
    
    results = {}
    
    def sample_fn(batch_size, return_all_steps=False):
        if diffusion_type == 'ddim':
            return diffusion.sample(
                image_size=config.image_size,
                batch_size=batch_size,
                channels=config.channels,
                ddim_timesteps=config.ddim_timesteps,
                eta=config.ddim_eta,
                return_all_steps=return_all_steps
            )
        else:
            return diffusion.sample(
                image_size=config.image_size,
                batch_size=batch_size,
                channels=config.channels,
                return_all_steps=return_all_steps
            )
    
    print(f"Generating {args.num_samples} samples...")
    with torch.no_grad():
        if args.save_animation:
            print("Generating samples with all steps for animation...")
            
            if use_ema:
                print("Using EMA weights for sampling...")
                with ema:
                    all_steps = sample_fn(args.animation_samples, return_all_steps=True)
            else:
                all_steps = sample_fn(args.animation_samples, return_all_steps=True)
            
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
        
        if use_ema:
            print("Using EMA weights for sampling...")
            with ema:
                samples = sample_fn(args.num_samples, return_all_steps=False)
        else:
            samples = sample_fn(args.num_samples, return_all_steps=False)
        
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
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    
    print("Loading checkpoint...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    
    saved_config = checkpoint.get('config', {})
    noise_schedule = saved_config.get('noise_schedule', 'linear')
    cosine_s = saved_config.get('cosine_s', 0.008)
    use_ema_saved = saved_config.get('use_ema', False)
    model_type = saved_config.get('model_type', 'unetpp')
    diffusion_type = saved_config.get('diffusion_type', 'ddim')
    use_deep_supervision = saved_config.get('use_deep_supervision', False)
    
    if args.model_type:
        model_type = args.model_type
    if args.diffusion_type:
        diffusion_type = args.diffusion_type
    
    print(f"Checkpoint model type: {saved_config.get('model_type', 'unknown')}")
    print(f"Checkpoint diffusion type: {saved_config.get('diffusion_type', 'unknown')}")
    print(f"Checkpoint noise schedule: {noise_schedule}")
    print(f"Checkpoint saved with EMA: {use_ema_saved}")
    print(f"Using model type: {model_type}")
    print(f"Using diffusion type: {diffusion_type}")
    
    config = Config(dataset=args.dataset)
    config.timesteps = args.timesteps
    config.model_channels = args.model_channels
    config.num_res_blocks = args.num_res_blocks
    config.noise_schedule = args.noise_schedule if args.noise_schedule else noise_schedule
    config.cosine_s = cosine_s
    config.model_type = model_type
    config.diffusion_type = diffusion_type
    config.use_deep_supervision = use_deep_supervision
    
    if args.ddim_timesteps:
        config.ddim_timesteps = args.ddim_timesteps
    else:
        config.ddim_timesteps = saved_config.get('ddim_timesteps', 50)
    
    if args.ddim_eta is not None:
        config.ddim_eta = args.ddim_eta
    else:
        config.ddim_eta = saved_config.get('ddim_eta', 0.0)
    
    print(f"Using noise schedule: {config.noise_schedule}")
    if diffusion_type == 'ddim':
        print(f"DDIM timesteps: {config.ddim_timesteps}")
        print(f"DDIM eta: {config.ddim_eta} (0.0 = deterministic)")
    
    device = config.device
    print(f"Using device: {device}")
    
    print("Initializing model...")
    unet = get_model(config).to(device)
    diffusion = get_diffusion(unet, config).to(device)
    
    use_ema = args.use_ema
    if use_ema and 'ema_state_dict' not in checkpoint:
        print("WARNING: EMA state not found in checkpoint, using regular weights instead")
        use_ema = False
    
    if use_ema:
        print("Loading EMA weights...")
        ema = EMA(diffusion, decay=args.ema_decay if args.ema_decay else 0.9999)
        ema.load_state_dict(checkpoint['ema_state_dict'])
        ema.ema_model.to(device)
    else:
        print("Loading regular model weights...")
        diffusion.load_state_dict(checkpoint['model_state_dict'])
    
    diffusion.eval()
    
    print("Loading dataset...")
    dataloader = get_dataloader(config, train=False)
    original_images, _ = next(iter(dataloader))
    original_images = original_images[:5].to(device)
    
    print("Visualizing diffusion process...")
    os.makedirs(config.image_dir, exist_ok=True)
    
    def sample_fn(batch_size):
        if diffusion_type == 'ddim':
            return diffusion.sample(
                image_size=config.image_size,
                batch_size=batch_size,
                channels=config.channels,
                ddim_timesteps=config.ddim_timesteps,
                eta=config.ddim_eta,
                return_all_steps=False
            )
        else:
            return diffusion.sample(
                image_size=config.image_size,
                batch_size=batch_size,
                channels=config.channels,
                return_all_steps=False
            )
    
    with torch.no_grad():
        t = torch.randint(0, config.timesteps, (original_images.shape[0],), device=device).long()
        noisy_images, _ = diffusion.forward_diffusion_sample(original_images, t)
        
        if use_ema:
            print("Using EMA weights for sampling...")
            with ema:
                reconstructed = sample_fn(original_images.shape[0])
        else:
            reconstructed = sample_fn(original_images.shape[0])
        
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
    
    train_parser.add_argument('--noise_schedule', type=str, default='cosine', choices=['linear', 'cosine'],
                              help='Noise schedule type (linear or cosine)')
    train_parser.add_argument('--cosine_s', type=float, default=0.008,
                              help='Offset parameter for cosine schedule')
    
    train_parser.add_argument('--lr_warmup_epochs', type=int, default=5,
                              help='Number of warmup epochs for learning rate')
    train_parser.add_argument('--lr_min', type=float, default=1e-6,
                              help='Minimum learning rate for cosine annealing')
    
    train_parser.add_argument('--no_ema', action='store_true',
                              help='Disable EMA')
    train_parser.add_argument('--ema_decay', type=float, default=0.9999,
                              help='EMA decay rate')
    train_parser.add_argument('--ema_update_every', type=int, default=1,
                              help='Update EMA every N steps')
    train_parser.add_argument('--ema_start_step', type=int, default=0,
                              help='Start EMA after N steps')
    
    train_parser.add_argument('--model_type', type=str, default='unetpp', choices=['unet', 'unetpp'],
                              help='Model type (unet or unetpp)')
    train_parser.add_argument('--use_deep_supervision', action='store_true',
                              help='Use deep supervision for UNet++')
    
    train_parser.add_argument('--diffusion_type', type=str, default='ddim', choices=['ddpm', 'ddim'],
                              help='Diffusion type (ddpm or ddim)')
    train_parser.add_argument('--ddim_timesteps', type=int, default=50,
                              help='Number of DDIM sampling steps (only if diffusion_type is ddim)')
    train_parser.add_argument('--ddim_eta', type=float, default=0.0,
                              help='DDIM eta parameter (0.0 for deterministic, 1.0 for DDPM-like)')
    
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
    
    generate_parser.add_argument('--noise_schedule', type=str, default=None, choices=['linear', 'cosine'],
                                 help='Override noise schedule type (if not specified, use checkpoint config)')
    generate_parser.add_argument('--use_ema', action='store_true',
                                 help='Use EMA weights for generation')
    generate_parser.add_argument('--ema_decay', type=float, default=None,
                                 help='EMA decay rate (if not specified, use default)')
    
    generate_parser.add_argument('--model_type', type=str, default=None, choices=['unet', 'unetpp'],
                                 help='Override model type (if not specified, use checkpoint config)')
    generate_parser.add_argument('--diffusion_type', type=str, default=None, choices=['ddpm', 'ddim'],
                                 help='Override diffusion type (if not specified, use checkpoint config)')
    generate_parser.add_argument('--ddim_timesteps', type=int, default=None,
                                 help='Override DDIM sampling steps (if not specified, use checkpoint config)')
    generate_parser.add_argument('--ddim_eta', type=float, default=None,
                                 help='Override DDIM eta parameter (if not specified, use checkpoint config)')
    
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
    
    visualize_parser.add_argument('--noise_schedule', type=str, default=None, choices=['linear', 'cosine'],
                                  help='Override noise schedule type (if not specified, use checkpoint config)')
    visualize_parser.add_argument('--use_ema', action='store_true',
                                  help='Use EMA weights for visualization')
    visualize_parser.add_argument('--ema_decay', type=float, default=None,
                                  help='EMA decay rate (if not specified, use default)')
    
    visualize_parser.add_argument('--model_type', type=str, default=None, choices=['unet', 'unetpp'],
                                  help='Override model type (if not specified, use checkpoint config)')
    visualize_parser.add_argument('--diffusion_type', type=str, default=None, choices=['ddpm', 'ddim'],
                                  help='Override diffusion type (if not specified, use checkpoint config)')
    visualize_parser.add_argument('--ddim_timesteps', type=int, default=None,
                                  help='Override DDIM sampling steps (if not specified, use checkpoint config)')
    visualize_parser.add_argument('--ddim_eta', type=float, default=None,
                                  help='Override DDIM eta parameter (if not specified, use checkpoint config)')
    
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
