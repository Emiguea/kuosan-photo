import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
import numpy as np
from scipy import linalg
from tqdm import tqdm

class InceptionV3FeatureExtractor(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        self.inception = models.inception_v3(pretrained=True, transform_input=False)
        self.inception.eval()
        self.inception.to(device)
        
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        x = self.transform(x)
        
        x = x.to(self.device)
        
        with torch.no_grad():
            x = self.inception.Conv2d_1a_3x3(x)
            x = self.inception.Conv2d_2a_3x3(x)
            x = self.inception.Conv2d_2b_3x3(x)
            x = F.max_pool2d(x, kernel_size=3, stride=2)
            x = self.inception.Conv2d_3b_1x1(x)
            x = self.inception.Conv2d_4a_3x3(x)
            x = F.max_pool2d(x, kernel_size=3, stride=2)
            x = self.inception.Mixed_5b(x)
            x = self.inception.Mixed_5c(x)
            x = self.inception.Mixed_5d(x)
            x = self.inception.Mixed_6a(x)
            x = self.inception.Mixed_6b(x)
            x = self.inception.Mixed_6c(x)
            x = self.inception.Mixed_6d(x)
            x = self.inception.Mixed_6e(x)
            x = self.inception.Mixed_7a(x)
            x = self.inception.Mixed_7b(x)
            x = self.inception.Mixed_7c(x)
            x = F.adaptive_avg_pool2d(x, (1, 1))
            features = x.view(x.size(0), -1)
            
            logits = self.inception.fc(features)
        
        return features, logits

def calculate_inception_score(logits, num_splits=10):
    if isinstance(logits, torch.Tensor):
        logits = logits.cpu().numpy()
    
    scores = []
    split_size = logits.shape[0] // num_splits
    
    for i in range(num_splits):
        start = i * split_size
        end = start + split_size if i != num_splits - 1 else logits.shape[0]
        split_logits = logits[start:end]
        
        p_yx = np.exp(split_logits) / np.sum(np.exp(split_logits), axis=1, keepdims=True)
        p_y = np.mean(p_yx, axis=0, keepdims=True)
        
        kl_d = p_yx * (np.log(p_yx + 1e-16) - np.log(p_y + 1e-16))
        kl_d = np.sum(kl_d, axis=1)
        avg_kl = np.mean(kl_d)
        
        is_score = np.exp(avg_kl)
        scores.append(is_score)
    
    return np.mean(scores), np.std(scores)

def calculate_fid(real_features, fake_features):
    if isinstance(real_features, torch.Tensor):
        real_features = real_features.cpu().numpy()
    if isinstance(fake_features, torch.Tensor):
        fake_features = fake_features.cpu().numpy()
    
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)
    
    mu_diff = mu_real - mu_fake
    
    covmean, _ = linalg.sqrtm(sigma_real.dot(sigma_fake), disp=False)
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = mu_diff.dot(mu_diff) + np.trace(sigma_real + sigma_fake - 2 * covmean)
    
    return fid

def extract_features(images, feature_extractor, batch_size=32):
    if isinstance(images, np.ndarray):
        images = torch.tensor(images)
    
    if images.dim() == 3:
        images = images.unsqueeze(0)
    
    if images.shape[1] not in [1, 3]:
        images = images.permute(0, 3, 1, 2)
    
    dataset = TensorDataset(images)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_features = []
    all_logits = []
    
    feature_extractor.eval()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Extracting features'):
            batch = batch[0].to(feature_extractor.device)
            features, logits = feature_extractor(batch)
            all_features.append(features.cpu())
            all_logits.append(logits.cpu())
    
    all_features = torch.cat(all_features, dim=0)
    all_logits = torch.cat(all_logits, dim=0)
    
    return all_features, all_logits

def evaluate_images(generated_images, real_images=None, device=None):
    print("Initializing InceptionV3 feature extractor...")
    feature_extractor = InceptionV3FeatureExtractor(device=device)
    
    results = {}
    
    print("Extracting features from generated images...")
    fake_features, fake_logits = extract_features(generated_images, feature_extractor)
    
    print("Calculating Inception Score...")
    is_mean, is_std = calculate_inception_score(fake_logits)
    results['inception_score_mean'] = is_mean
    results['inception_score_std'] = is_std
    print(f"Inception Score: {is_mean:.4f} ± {is_std:.4f}")
    
    if real_images is not None:
        print("Extracting features from real images...")
        real_features, _ = extract_features(real_images, feature_extractor)
        
        print("Calculating FID...")
        fid_score = calculate_fid(real_features, fake_features)
        results['fid'] = fid_score
        print(f"FID Score: {fid_score:.4f}")
    
    return results

def simple_evaluation(generated_images, real_images=None):
    if isinstance(generated_images, torch.Tensor):
        generated_images = generated_images.cpu().numpy()
    if real_images is not None and isinstance(real_images, torch.Tensor):
        real_images = real_images.cpu().numpy()
    
    results = {}
    
    results['generated_mean'] = np.mean(generated_images)
    results['generated_std'] = np.std(generated_images)
    results['generated_min'] = np.min(generated_images)
    results['generated_max'] = np.max(generated_images)
    
    if real_images is not None:
        results['real_mean'] = np.mean(real_images)
        results['real_std'] = np.std(real_images)
        results['real_min'] = np.min(real_images)
        results['real_max'] = np.max(real_images)
        
        mse = np.mean((generated_images - real_images) ** 2)
        results['mse'] = mse
        print(f"MSE: {mse:.4f}")
    
    print(f"Generated images - Mean: {results['generated_mean']:.4f}, Std: {results['generated_std']:.4f}")
    
    return results
