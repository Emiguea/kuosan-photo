import os
import glob
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from src.config.config import Config
from src.data.dataloader import get_dataloader, inverse_normalize
from src.models.unet import UNet
from src.models.unetpp import UNetPlusPlus
from src.models.ddpm import DDPM
from src.models.ddim import DDIM
from src.utils.ema import EMA
from src.utils.scheduler import get_warmup_cosine_scheduler


def get_model(config):
    model_type = getattr(config, 'model_type', 'unet').lower()
    if model_type == 'unetpp':
        return UNetPlusPlus(config)
    else:
        return UNet(config)


def get_diffusion(model, config):
    diffusion_type = getattr(config, 'diffusion_type', 'ddpm').lower()
    if diffusion_type == 'ddim':
        return DDIM(model, config)
    else:
        return DDPM(model, config)


def _save_light_checkpoint(model, ema, epoch, loss, global_step, config, filepath):
    save_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'loss': loss,
        'global_step': global_step,
        'is_light_checkpoint': True,
        'config': {
            'noise_schedule': getattr(config, 'noise_schedule', 'linear'),
            'cosine_s': getattr(config, 'cosine_s', 0.008),
            'use_ema': getattr(config, 'use_ema', False),
            'ema_decay': getattr(config, 'ema_decay', 0.9999),
            'model_type': getattr(config, 'model_type', 'unetpp'),
            'diffusion_type': getattr(config, 'diffusion_type', 'ddim'),
            'use_deep_supervision': getattr(config, 'use_deep_supervision', False),
            'ddim_timesteps': getattr(config, 'ddim_timesteps', 50),
            'ddim_eta': getattr(config, 'ddim_eta', 0.0),
        }
    }
    
    if ema is not None:
        save_dict['ema_state_dict'] = ema.state_dict()
    
    torch.save(save_dict, filepath)
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"Saved light checkpoint: {filepath} ({file_size_mb:.2f} MB)")


def _save_full_checkpoint(model, ema, optimizer, scheduler, epoch, loss, global_step, config, filepath):
    save_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
        'global_step': global_step,
        'is_light_checkpoint': False,
        'config': {
            'noise_schedule': getattr(config, 'noise_schedule', 'linear'),
            'cosine_s': getattr(config, 'cosine_s', 0.008),
            'use_ema': getattr(config, 'use_ema', False),
            'ema_decay': getattr(config, 'ema_decay', 0.9999),
            'model_type': getattr(config, 'model_type', 'unetpp'),
            'diffusion_type': getattr(config, 'diffusion_type', 'ddim'),
            'use_deep_supervision': getattr(config, 'use_deep_supervision', False),
            'ddim_timesteps': getattr(config, 'ddim_timesteps', 50),
            'ddim_eta': getattr(config, 'ddim_eta', 0.0),
        }
    }
    
    if ema is not None:
        save_dict['ema_state_dict'] = ema.state_dict()
    
    torch.save(save_dict, filepath)
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"Saved full checkpoint: {filepath} ({file_size_mb:.2f} MB)")


def _cleanup_old_checkpoints(model_dir, keep_last_n, current_epoch, save_freq):
    if keep_last_n <= 0:
        return
    
    pattern = os.path.join(model_dir, 'checkpoint_epoch_*.pt')
    checkpoints = glob.glob(pattern)
    
    checkpoint_epochs = []
    for cp in checkpoints:
        try:
            filename = os.path.basename(cp)
            epoch_str = filename.replace('checkpoint_epoch_', '').replace('.pt', '')
            epoch = int(epoch_str)
            checkpoint_epochs.append((epoch, cp))
        except ValueError:
            continue
    
    checkpoint_epochs.sort(key=lambda x: x[0], reverse=True)
    
    checkpoints_to_remove = checkpoint_epochs[keep_last_n:]
    
    for epoch, filepath in checkpoints_to_remove:
        try:
            file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
            os.remove(filepath)
            print(f"Removed old checkpoint: {filepath} (freed {file_size_mb:.2f} MB)")
        except OSError as e:
            print(f"Warning: Could not remove {filepath}: {e}")


def train(config):
    device = config.device
    print(f"Using device: {device}")
    
    print("Loading dataset...")
    dataloader = get_dataloader(config, train=True)
    print(f"Dataset loaded. Number of batches: {len(dataloader)}")
    
    print("Initializing model...")
    model_type = getattr(config, 'model_type', 'unetpp')
    diffusion_type = getattr(config, 'diffusion_type', 'ddim')
    print(f"Model type: {model_type}")
    print(f"Diffusion type: {diffusion_type}")
    
    unet = get_model(config).to(device)
    ddpm = get_diffusion(unet, config).to(device)
    
    optimizer = optim.Adam(ddpm.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    scheduler = get_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.lr_warmup_epochs,
        total_epochs=config.epochs,
        lr_min=config.lr_min
    )
    
    ema = None
    if config.use_ema:
        print("Initializing EMA...")
        ema = EMA(
            ddpm,
            decay=config.ema_decay,
            update_every=config.ema_update_every,
            start_step=config.ema_start_step
        )
        print(f"EMA enabled with decay={config.ema_decay}, update_every={config.ema_update_every}")
    
    start_epoch = 0
    best_loss = float('inf')
    global_step = 0
    
    os.makedirs(config.model_dir, exist_ok=True)
    os.makedirs(config.image_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    noise_schedule_type = getattr(config, 'noise_schedule', 'linear')
    save_full_checkpoint = getattr(config, 'save_full_checkpoint', False)
    save_full_freq = getattr(config, 'save_full_freq', 20)
    keep_last_n_checkpoints = getattr(config, 'keep_last_n_checkpoints', 5)
    
    print(f"Noise schedule: {noise_schedule_type}")
    print(f"Learning rate warmup epochs: {config.lr_warmup_epochs}")
    print(f"Total epochs: {config.epochs}")
    print(f"Save full checkpoint: {save_full_checkpoint}")
    if save_full_checkpoint:
        print(f"Save full checkpoint frequency: every {save_full_freq} epochs")
    print(f"Keep last {keep_last_n_checkpoints} checkpoints")
    print("Starting training...")
    
    for epoch in range(start_epoch, config.epochs):
        ddpm.train()
        epoch_loss = 0.0
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{config.epochs}, Learning Rate: {current_lr:.2e}")
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.epochs}")
        for step, (batch, _) in enumerate(pbar):
            batch = batch.to(device)
            
            t = torch.randint(0, config.timesteps, (batch.shape[0],), device=device).long()
            
            loss = ddpm.get_loss(batch, t)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=1.0)
            optimizer.step()
            
            if ema is not None:
                ema.update(ddpm)
            
            epoch_loss += loss.item()
            global_step += 1
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "LR": f"{current_lr:.2e}"})
            
            if step % config.log_freq == 0:
                log_file = os.path.join(config.log_dir, 'train.log')
                with open(log_file, 'a') as f:
                    f.write(f"Epoch {epoch+1}, Step {step}, Global Step {global_step}, "
                            f"Loss: {loss.item():.4f}, LR: {current_lr:.2e}\n")
        
        scheduler.step()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_model_path = os.path.join(config.model_dir, 'best_model.pt')
            _save_full_checkpoint(
                ddpm, ema, optimizer, scheduler, epoch, avg_loss, global_step, config, best_model_path
            )
            print(f"Saved best model with loss: {avg_loss:.4f}")
        
        if (epoch + 1) % config.save_freq == 0:
            current_epoch = epoch + 1
            checkpoint_path = os.path.join(config.model_dir, f'checkpoint_epoch_{current_epoch}.pt')
            
            is_full_save = save_full_checkpoint and (current_epoch % save_full_freq == 0)
            
            if is_full_save:
                _save_full_checkpoint(
                    ddpm, ema, optimizer, scheduler, epoch, avg_loss, global_step, config, checkpoint_path
                )
            else:
                _save_light_checkpoint(
                    ddpm, ema, epoch, avg_loss, global_step, config, checkpoint_path
                )
            
            _cleanup_old_checkpoints(
                config.model_dir, keep_last_n_checkpoints, current_epoch, config.save_freq
            )
            
            ddpm.eval()
            with torch.no_grad():
                print("Generating samples...")
                
                diffusion_type = getattr(config, 'diffusion_type', 'ddim')
                
                if ema is not None:
                    print("Using EMA weights for sampling...")
                    with ema:
                        if diffusion_type == 'ddim':
                            ddim_timesteps = getattr(config, 'ddim_timesteps', 50)
                            ddim_eta = getattr(config, 'ddim_eta', 0.0)
                            print(f"Using DDIM sampling with {ddim_timesteps} steps, eta={ddim_eta}")
                            samples = ddpm.sample(
                                image_size=config.image_size,
                                batch_size=config.sample_num,
                                channels=config.channels,
                                ddim_timesteps=ddim_timesteps,
                                eta=ddim_eta
                            )
                        else:
                            samples = ddpm.sample(
                                image_size=config.image_size,
                                batch_size=config.sample_num,
                                channels=config.channels
                            )
                else:
                    if diffusion_type == 'ddim':
                        ddim_timesteps = getattr(config, 'ddim_timesteps', 50)
                        ddim_eta = getattr(config, 'ddim_eta', 0.0)
                        print(f"Using DDIM sampling with {ddim_timesteps} steps, eta={ddim_eta}")
                        samples = ddpm.sample(
                            image_size=config.image_size,
                            batch_size=config.sample_num,
                            channels=config.channels,
                            ddim_timesteps=ddim_timesteps,
                            eta=ddim_eta
                        )
                    else:
                        samples = ddpm.sample(
                            image_size=config.image_size,
                            batch_size=config.sample_num,
                            channels=config.channels
                        )
                
                samples = inverse_normalize(samples, config.dataset)
                if isinstance(samples, np.ndarray):
                    samples = np.clip(samples, 0, 1)
                else:
                    samples = samples.clamp(0, 1).cpu().numpy()
                
                nrow = int(config.sample_num ** 0.5)
                fig, axes = plt.subplots(nrow, nrow, figsize=(10, 10))
                for i, ax in enumerate(axes.flat):
                    if i < len(samples):
                        img = samples[i]
                        if img.ndim == 3 and img.shape[-1] == 1:
                            ax.imshow(img.squeeze(), cmap='gray')
                        elif img.ndim == 3:
                            ax.imshow(img)
                        elif img.ndim == 2:
                            ax.imshow(img, cmap='gray')
                    ax.axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(config.image_dir, f'samples_epoch_{epoch+1}.png'))
                plt.close()
                print(f"Saved samples to {config.image_dir}/samples_epoch_{epoch+1}.png")
    
    print("Training completed!")
    final_model_path = os.path.join(config.model_dir, 'final_model.pt')
    _save_full_checkpoint(
        ddpm, ema, optimizer, scheduler, config.epochs - 1, avg_loss, global_step, config, final_model_path
    )
    print("Saved final model.")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train DDPM model')
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'],
                        help='Dataset to use (mnist or cifar10)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    
    parser.add_argument('--noise_schedule', type=str, default='cosine', choices=['linear', 'cosine'],
                        help='Noise schedule type (linear or cosine)')
    parser.add_argument('--cosine_s', type=float, default=0.008,
                        help='Offset parameter for cosine schedule')
    
    parser.add_argument('--lr_warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs for learning rate')
    parser.add_argument('--lr_min', type=float, default=1e-6,
                        help='Minimum learning rate for cosine annealing')
    
    parser.add_argument('--no_ema', action='store_true',
                        help='Disable EMA')
    parser.add_argument('--ema_decay', type=float, default=0.9999,
                        help='EMA decay rate')
    parser.add_argument('--ema_update_every', type=int, default=1,
                        help='Update EMA every N steps')
    parser.add_argument('--ema_start_step', type=int, default=0,
                        help='Start EMA after N steps')
    
    parser.add_argument('--save_full_checkpoint', action='store_true',
                        help='Save full checkpoints (including optimizer and scheduler states)')
    parser.add_argument('--save_full_freq', type=int, default=20,
                        help='Save full checkpoint every N epochs (only if --save_full_checkpoint is set)')
    parser.add_argument('--keep_last_n_checkpoints', type=int, default=5,
                        help='Keep only last N checkpoints (0 to keep all)')
    
    parser.add_argument('--model_type', type=str, default='unetpp', choices=['unet', 'unetpp'],
                        help='Model type (unet or unetpp)')
    parser.add_argument('--use_deep_supervision', action='store_true',
                        help='Use deep supervision for UNet++')
    
    parser.add_argument('--diffusion_type', type=str, default='ddim', choices=['ddpm', 'ddim'],
                        help='Diffusion type (ddpm or ddim)')
    parser.add_argument('--ddim_timesteps', type=int, default=50,
                        help='Number of DDIM sampling steps (only if diffusion_type is ddim)')
    parser.add_argument('--ddim_eta', type=float, default=0.0,
                        help='DDIM eta parameter (0.0 for deterministic, 1.0 for DDPM-like)')
    
    args = parser.parse_args()
    
    config = Config(dataset=args.dataset)
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.lr = args.lr
    config.timesteps = args.timesteps
    
    config.noise_schedule = args.noise_schedule
    config.cosine_s = args.cosine_s
    
    config.lr_warmup_epochs = args.lr_warmup_epochs
    config.lr_min = args.lr_min
    
    config.use_ema = not args.no_ema
    config.ema_decay = args.ema_decay
    config.ema_update_every = args.ema_update_every
    config.ema_start_step = args.ema_start_step
    
    config.save_full_checkpoint = args.save_full_checkpoint
    config.save_full_freq = args.save_full_freq
    config.keep_last_n_checkpoints = args.keep_last_n_checkpoints
    
    config.model_type = args.model_type
    config.use_deep_supervision = args.use_deep_supervision
    
    config.diffusion_type = args.diffusion_type
    config.ddim_timesteps = args.ddim_timesteps
    config.ddim_eta = args.ddim_eta
    
    train(config)
