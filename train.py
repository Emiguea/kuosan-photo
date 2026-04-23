import os
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.config.config import Config
from src.data.dataloader import get_dataloader, inverse_normalize
from src.models.unet import UNet
from src.models.ddpm import DDPM

def train(config):
    device = config.device
    print(f"Using device: {device}")
    
    print("Loading dataset...")
    dataloader = get_dataloader(config, train=True)
    print(f"Dataset loaded. Number of batches: {len(dataloader)}")
    
    print("Initializing model...")
    unet = UNet(config).to(device)
    ddpm = DDPM(unet, config).to(device)
    
    optimizer = optim.Adam(ddpm.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    start_epoch = 0
    best_loss = float('inf')
    
    os.makedirs(config.model_dir, exist_ok=True)
    os.makedirs(config.image_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    print("Starting training...")
    for epoch in range(start_epoch, config.epochs):
        ddpm.train()
        epoch_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.epochs}")
        for step, (batch, _) in enumerate(pbar):
            batch = batch.to(device)
            
            t = torch.randint(0, config.timesteps, (batch.shape[0],), device=device).long()
            
            loss = ddpm.get_loss(batch, t)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
            if step % config.log_freq == 0:
                log_file = os.path.join(config.log_dir, 'train.log')
                with open(log_file, 'a') as f:
                    f.write(f"Epoch {epoch+1}, Step {step}, Loss: {loss.item():.4f}\n")
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': ddpm.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(config.model_dir, 'best_model.pt'))
            print(f"Saved best model with loss: {avg_loss:.4f}")
        
        if (epoch + 1) % config.save_freq == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': ddpm.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(config.model_dir, f'checkpoint_epoch_{epoch+1}.pt'))
            print(f"Saved checkpoint at epoch {epoch+1}")
            
            ddpm.eval()
            with torch.no_grad():
                print("Generating samples...")
                samples = ddpm.sample(
                    image_size=config.image_size,
                    batch_size=config.sample_num,
                    channels=config.channels
                )
                
                samples = inverse_normalize(samples, config.dataset)
                samples = samples.clamp(0, 1)
                
                nrow = int(config.sample_num ** 0.5)
                fig, axes = plt.subplots(nrow, nrow, figsize=(10, 10))
                for i, ax in enumerate(axes.flat):
                    if i < len(samples):
                        img = samples[i].cpu().permute(1, 2, 0).numpy()
                        if config.channels == 1:
                            ax.imshow(img.squeeze(), cmap='gray')
                        else:
                            ax.imshow(img)
                    ax.axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(config.image_dir, f'samples_epoch_{epoch+1}.png'))
                plt.close()
                print(f"Saved samples to {config.image_dir}/samples_epoch_{epoch+1}.png")
    
    print("Training completed!")
    torch.save({
        'epoch': config.epochs - 1,
        'model_state_dict': ddpm.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
    }, os.path.join(config.model_dir, 'final_model.pt'))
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
    
    args = parser.parse_args()
    
    config = Config(dataset=args.dataset)
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.lr = args.lr
    config.timesteps = args.timesteps
    
    train(config)
