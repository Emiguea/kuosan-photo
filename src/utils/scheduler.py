import math
import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, warmup_start_lr=0.0, eta_min=0.0,
                 last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            warmup_ratio = self.last_epoch / max(1, self.warmup_epochs)
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * warmup_ratio
                for base_lr in self.base_lrs
            ]
        else:
            progress = (self.last_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            return [
                self.eta_min + 0.5 * (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


class WarmupCosineAnnealingWarmRestartsLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, T_0, T_mult=1, eta_min=0.0,
                 warmup_start_lr=0.0, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_start_lr = warmup_start_lr
        self.current_T = T_0
        self.T_i = T_0
        self.T_cur = last_epoch
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            warmup_ratio = self.last_epoch / max(1, self.warmup_epochs)
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * warmup_ratio
                for base_lr in self.base_lrs
            ]
        else:
            if self.T_cur >= self.T_i:
                self.T_cur = self.T_cur - self.T_i
                self.T_i = self.T_i * self.T_mult
            
            return [
                self.eta_min + 0.5 * (base_lr - self.eta_min) * (1 + math.cos(math.pi * self.T_cur / self.T_i))
                for base_lr in self.base_lrs
            ]
    
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
        else:
            if epoch >= self.warmup_epochs:
                self.T_cur = epoch - self.warmup_epochs
            else:
                self.T_cur = 0
        
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs, lr_min=0.0):
    return WarmupCosineAnnealingLR(
        optimizer,
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
        warmup_start_lr=0.0,
        eta_min=lr_min
    )
