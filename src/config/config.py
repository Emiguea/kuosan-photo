import torch

class Config:
    def __init__(self, dataset='mnist'):
        self.dataset = dataset
        
        if dataset == 'mnist':
            self.image_size = 28
            self.channels = 1
            self.num_classes = 10
        elif dataset == 'cifar10':
            self.image_size = 32
            self.channels = 3
            self.num_classes = 10
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
        
        self.timesteps = 1000
        self.beta_start = 1e-4
        self.beta_end = 0.02
        
        self.noise_schedule = 'cosine'
        self.cosine_s = 0.008
        
        self.batch_size = 128
        self.epochs = 50
        self.lr = 2e-4
        self.weight_decay = 0.0
        
        self.lr_warmup_epochs = 5
        self.lr_min = 1e-6
        
        self.use_ema = True
        self.ema_decay = 0.9999
        self.ema_update_every = 1
        self.ema_start_step = 0
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model_type = 'unetpp'
        self.model_channels = 128
        self.channel_mults = (1, 2, 2, 2)
        self.num_res_blocks = 2
        self.attention_resolutions = (16,)
        self.dropout = 0.1
        self.use_deep_supervision = False
        
        self.diffusion_type = 'ddim'
        self.ddim_timesteps = 50
        self.ddim_eta = 0.0
        
        self.sample_num = 64
        self.save_freq = 5
        self.log_freq = 100
        
        self.save_full_checkpoint = False
        self.save_full_freq = 20
        self.keep_last_n_checkpoints = 5
        
        self.output_dir = 'outputs'
        self.image_dir = f'{self.output_dir}/images'
        self.animation_dir = f'{self.output_dir}/animations'
        self.model_dir = f'{self.output_dir}/models'
        self.log_dir = f'{self.output_dir}/logs'
