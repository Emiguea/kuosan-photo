import torch
import torch.nn as nn
from copy import deepcopy


class EMA:
    def __init__(self, model, decay=0.9999, update_every=1, start_step=0, device=None):
        self.model = model
        self.decay = decay
        self.update_every = update_every
        self.start_step = start_step
        self.step = 0
        
        if device is None:
            device = next(model.parameters()).device
        self.device = device
        
        self.ema_model = deepcopy(model).to(device)
        self.ema_model.eval()
        
        for param in self.ema_model.parameters():
            param.requires_grad_(False)
    
    def _update(self, model):
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(model_param.data, alpha=1 - self.decay)
    
    def update(self, model=None):
        if model is None:
            model = self.model
        
        self.step += 1
        if self.step < self.start_step:
            return
        
        if self.step % self.update_every == 0:
            self._update(model)
    
    def state_dict(self):
        return {
            'step': self.step,
            'decay': self.decay,
            'update_every': self.update_every,
            'start_step': self.start_step,
            'ema_model_state_dict': self.ema_model.state_dict()
        }
    
    def load_state_dict(self, state_dict):
        self.step = state_dict['step']
        self.decay = state_dict.get('decay', self.decay)
        self.update_every = state_dict.get('update_every', self.update_every)
        self.start_step = state_dict.get('start_step', self.start_step)
        self.ema_model.load_state_dict(state_dict['ema_model_state_dict'])
    
    def __enter__(self):
        self.original_state_dict = deepcopy(self.model.state_dict())
        self.model.load_state_dict(self.ema_model.state_dict())
        return self.model
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.model.load_state_dict(self.original_state_dict)
        return False
    
    def eval(self):
        self.ema_model.eval()
    
    def train(self, mode=True):
        self.ema_model.train(mode)
