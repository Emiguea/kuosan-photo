import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import Compose, ToTensor, Normalize, Lambda

def get_dataloader(config, train=True):
    dataset = config.dataset
    batch_size = config.batch_size
    
    if dataset == 'mnist':
        transform = Compose([
            ToTensor(),
            Normalize((0.5,), (0.5,))
        ])
        
        data = datasets.MNIST(
            root='./data',
            train=train,
            download=True,
            transform=transform
        )
        
    elif dataset == 'cifar10':
        transform = Compose([
            ToTensor(),
            Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        data = datasets.CIFAR10(
            root='./data',
            train=train,
            download=True,
            transform=transform
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    dataloader = DataLoader(
        data,
        batch_size=batch_size,
        shuffle=train,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    return dataloader

def inverse_normalize(tensor, dataset='mnist'):
    is_numpy = isinstance(tensor, np.ndarray)
    if is_numpy:
        tensor = torch.tensor(tensor)
    
    if dataset == 'mnist':
        mean = torch.tensor([0.5])
        std = torch.tensor([0.5])
    elif dataset == 'cifar10':
        mean = torch.tensor([0.5, 0.5, 0.5])
        std = torch.tensor([0.5, 0.5, 0.5])
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    mean = mean.view(-1, 1, 1).to(tensor.device)
    std = std.view(-1, 1, 1).to(tensor.device)
    
    result = tensor * std + mean
    
    if is_numpy:
        result = result.cpu().numpy()
    
    return result
