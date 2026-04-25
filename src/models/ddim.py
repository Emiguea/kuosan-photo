import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class DDIM(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        self.device = config.device
        
        self.timesteps = config.timesteps
        self.beta_start = config.beta_start
        self.beta_end = config.beta_end
        
        if hasattr(config, 'noise_schedule') and config.noise_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(config.cosine_s if hasattr(config, 'cosine_s') else 0.008)
        else:
            self.betas = self._linear_beta_schedule()
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
    
    def _linear_beta_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.timesteps, device=self.device)
    
    def _cosine_beta_schedule(self, s=0.008):
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def _extract(self, a, t, x_shape):
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)
    
    def forward_diffusion_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise, noise
    
    @torch.no_grad()
    def ddim_sample_step(self, x, t, t_prev, eta=0.0, use_ddpm_sampling=False):
        sqrt_alpha_t = self._extract(torch.sqrt(self.alphas_cumprod), t, x.shape)
        sqrt_alpha_prev = self._extract(torch.sqrt(self.alphas_cumprod), t_prev, x.shape)
        sqrt_one_minus_alpha_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_one_minus_alpha_prev = self._extract(self.sqrt_one_minus_alphas_cumprod, t_prev, x.shape)
        
        alpha_cumprod_t = self._extract(self.alphas_cumprod, t, x.shape)
        alpha_cumprod_prev = self._extract(self.alphas_cumprod, t_prev, x.shape)
        
        epsilon_t = self.model(x, t)
        
        pred_x0 = (x - sqrt_one_minus_alpha_t * epsilon_t) / sqrt_alpha_t
        
        sigma_t = eta * torch.sqrt(
            (1 - alpha_cumprod_prev / alpha_cumprod_t) *
            (1 - alpha_cumprod_t / alpha_cumprod_prev)
        )
        
        if use_ddpm_sampling:
            beta_t = self._extract(self.betas, t, x.shape)
            sqrt_recip_alpha_t = self._extract(self.sqrt_recip_alphas, t, x.shape)
            
            model_mean = sqrt_recip_alpha_t * (x - beta_t * epsilon_t / sqrt_one_minus_alpha_t)
            
            posterior_variance = self._extract(self.posterior_variance, t, x.shape)
            
            if t_prev[0] == 0:
                return model_mean
            else:
                noise = torch.randn_like(x)
                return model_mean + torch.sqrt(posterior_variance) * noise
        
        else:
            pred_dir_xt = sqrt_one_minus_alpha_prev ** 2 - sigma_t ** 2
            pred_dir_xt = torch.sqrt(torch.clamp(pred_dir_xt, min=0.0)) * epsilon_t
            
            x_prev = sqrt_alpha_prev * pred_x0 + pred_dir_xt
            
            if eta > 0:
                noise = torch.randn_like(x)
                x_prev = x_prev + sigma_t * noise
            
            return x_prev
    
    @torch.no_grad()
    def ddim_sample_loop(self, shape, ddim_timesteps=50, eta=0.0, use_ddpm_sampling=False, 
                         return_all_steps=False, clip_denoised=True, show_progress=True):
        batch_size = shape[0]
        img = torch.randn(shape, device=self.device)
        imgs = []
        
        if ddim_timesteps >= self.timesteps:
            ddim_timesteps = self.timesteps
            step_ratio = 1
        else:
            step_ratio = self.timesteps // ddim_timesteps
        
        seq = list(range(0, self.timesteps, step_ratio))
        seq_next = [-1] + seq[:-1]
        
        if show_progress:
            iterator = tqdm(reversed(list(zip(seq, seq_next))), 
                          desc='DDIM Sampling', total=len(seq))
        else:
            iterator = reversed(list(zip(seq, seq_next)))
        
        for i, j in iterator:
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            t_prev = torch.full((batch_size,), j if j >= 0 else 0, device=self.device, dtype=torch.long)
            
            img = self.ddim_sample_step(img, t, t_prev, eta=eta, use_ddpm_sampling=use_ddpm_sampling)
            
            if clip_denoised:
                img = torch.clamp(img, -1.0, 1.0)
            
            if return_all_steps:
                imgs.append(img.cpu().numpy())
        
        if return_all_steps:
            return np.array(imgs)
        return img
    
    @torch.no_grad()
    def sample(self, image_size, batch_size=16, channels=3, ddim_timesteps=50, 
               eta=0.0, use_ddpm_sampling=False, return_all_steps=False, 
               clip_denoised=True, show_progress=True):
        return self.ddim_sample_loop(
            shape=(batch_size, channels, image_size, image_size),
            ddim_timesteps=ddim_timesteps,
            eta=eta,
            use_ddpm_sampling=use_ddpm_sampling,
            return_all_steps=return_all_steps,
            clip_denoised=clip_denoised,
            show_progress=show_progress
        )
    
    def get_loss(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        
        x_noisy, noise = self.forward_diffusion_sample(x_0, t, noise)
        predicted_noise = self.model(x_noisy, t)
        
        if hasattr(self.config, 'use_deep_supervision') and self.config.use_deep_supervision:
            if isinstance(predicted_noise, tuple):
                loss = 0.0
                for pred in predicted_noise:
                    loss = loss + F.mse_loss(noise, pred)
                return loss / len(predicted_noise)
        
        return F.mse_loss(noise, predicted_noise)


class DDIMSampler:
    def __init__(self, model, config, ddim_timesteps=50, eta=0.0):
        self.model = model
        self.config = config
        self.device = config.device
        self.ddim_timesteps = ddim_timesteps
        self.eta = eta
        
        self.timesteps = config.timesteps
        self.beta_start = config.beta_start
        self.beta_end = config.beta_end
        
        if hasattr(config, 'noise_schedule') and config.noise_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(config.cosine_s if hasattr(config, 'cosine_s') else 0.008)
        else:
            self.betas = self._linear_beta_schedule()
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        self._init_ddim_schedule()
    
    def _linear_beta_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.timesteps, device=self.device)
    
    def _cosine_beta_schedule(self, s=0.008):
        steps = self.timesteps + 1
        x = torch.linspace(0, self.timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos(((x / self.timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def _init_ddim_schedule(self):
        step_ratio = self.timesteps // self.ddim_timesteps
        self.ddim_seq = list(range(0, self.timesteps, step_ratio))
        self.ddim_seq_next = [-1] + self.ddim_seq[:-1]
        
        self.ddim_alphas_cumprod = self.alphas_cumprod[self.ddim_seq]
        self.ddim_alphas_cumprod_prev = torch.tensor(
            [self.alphas_cumprod[0]] + [self.alphas_cumprod[i] for i in self.ddim_seq[:-1]],
            device=self.device
        )
        
        self.ddim_sigmas = self.eta * torch.sqrt(
            (1 - self.ddim_alphas_cumprod_prev / self.ddim_alphas_cumprod) *
            (1 - self.ddim_alphas_cumprod / self.ddim_alphas_cumprod_prev)
        )
    
    def set_timesteps(self, ddim_timesteps):
        self.ddim_timesteps = min(ddim_timesteps, self.timesteps)
        self._init_ddim_schedule()
    
    @torch.no_grad()
    def sample(self, shape, return_all_steps=False, clip_denoised=True, show_progress=True):
        batch_size = shape[0]
        img = torch.randn(shape, device=self.device)
        imgs = []
        
        if show_progress:
            iterator = tqdm(reversed(list(enumerate(self.ddim_seq))), 
                          desc='DDIM Fast Sampling', total=len(self.ddim_seq))
        else:
            iterator = reversed(list(enumerate(self.ddim_seq)))
        
        for idx, step in iterator:
            t = torch.full((batch_size,), step, device=self.device, dtype=torch.long)
            t_prev = self.ddim_seq_next[idx]
            t_prev_tensor = torch.full((batch_size,), max(t_prev, 0), device=self.device, dtype=torch.long)
            
            epsilon_t = self.model(img, t)
            
            alpha_cumprod_t = self.ddim_alphas_cumprod[idx]
            alpha_cumprod_prev = self.ddim_alphas_cumprod_prev[idx]
            sigma_t = self.ddim_sigmas[idx]
            
            sqrt_alpha_t = torch.sqrt(alpha_cumprod_t)
            sqrt_alpha_prev = torch.sqrt(alpha_cumprod_prev)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_cumprod_t)
            sqrt_one_minus_alpha_prev = torch.sqrt(1 - alpha_cumprod_prev)
            
            sqrt_alpha_t = sqrt_alpha_t.view(1, 1, 1, 1)
            sqrt_alpha_prev = sqrt_alpha_prev.view(1, 1, 1, 1)
            sqrt_one_minus_alpha_t = sqrt_one_minus_alpha_t.view(1, 1, 1, 1)
            sqrt_one_minus_alpha_prev = sqrt_one_minus_alpha_prev.view(1, 1, 1, 1)
            sigma_t = sigma_t.view(1, 1, 1, 1)
            
            pred_x0 = (img - sqrt_one_minus_alpha_t * epsilon_t) / sqrt_alpha_t
            
            if clip_denoised:
                pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
            
            pred_dir_xt = torch.sqrt(sqrt_one_minus_alpha_prev ** 2 - sigma_t ** 2) * epsilon_t
            
            img = sqrt_alpha_prev * pred_x0 + pred_dir_xt
            
            if self.eta > 0 and t_prev >= 0:
                noise = torch.randn_like(img)
                img = img + sigma_t * noise
            
            if return_all_steps:
                imgs.append(img.cpu().numpy())
        
        if return_all_steps:
            return np.array(imgs)
        return img
