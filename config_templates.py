"""
Configuration template for easy customization
Copy and modify this file to create your own training configurations
"""

# ===========================
# BASIC CONFIGURATION
# ===========================
CONFIG_BASIC = {
    # Device
    'device': 'cuda',  # 'cuda' or 'cpu'
    
    # Image settings
    'image_size': 224,
    
    # Training hyperparameters
    'batch_size': 16,
    'num_epochs': 20,
    'learning_rate': 0.001,
    'weight_decay': 1e-3,
    
    # Data splitting
    'train_split': 0.8,  # 80% train, 20% val
    
    # Data loading
    'num_workers': 0,
}


# ===========================
# LIGHTWEIGHT CONFIGURATION (For low-end GPUs or CPU)
# ===========================
CONFIG_LIGHTWEIGHT = {
    'device': 'cpu',
    'image_size': 128,  # Smaller images
    'batch_size': 8,    # Smaller batches
    'num_epochs': 10,
    'learning_rate': 0.0005,
    'weight_decay': 1e-4,
    'train_split': 0.8,
    'num_workers': 0,
}


# ===========================
# HIGH PERFORMANCE CONFIGURATION (For powerful GPUs)
# ===========================
CONFIG_HIGH_PERFORMANCE = {
    'device': 'cuda',
    'image_size': 384,  # Larger images
    'batch_size': 64,   # Larger batches
    'num_epochs': 50,   # More epochs
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'train_split': 0.8,
    'num_workers': 4,   # Multiple workers
}


# ===========================
# QUICK TEST CONFIGURATION (For debugging)
# ===========================
CONFIG_QUICK_TEST = {
    'device': 'cuda',
    'image_size': 128,
    'batch_size': 4,
    'num_epochs': 2,  # Just 2 epochs to test
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'train_split': 0.8,
    'num_workers': 0,
}


# ===========================
# USAGE INSTRUCTIONS
# ===========================
"""
1. USING DEFAULT CONFIGURATION:
   
   In train.py, the CONFIG dictionary is already set up:
   python train.py
   

2. USING ALTERNATIVE CONFIGURATIONS:
   
   Copy the desired config and paste it in train.py:
   
   # Replace CONFIG in train.py with:
   CONFIG = CONFIG_LIGHTWEIGHT  # or any other config
   
   Then run:
   python train.py


3. CUSTOM CONFIGURATION:
   
   Create your own:
   
   CONFIG = {
       'device': 'cuda',
       'image_size': 256,
       'batch_size': 32,
       'num_epochs': 30,
       'learning_rate': 0.0005,
       'weight_decay': 1e-5,
       'train_split': 0.85,  # 85% train
       'num_workers': 2,
   }


4. PARAMETER MEANINGS:

   device:       'cuda' for GPU, 'cpu' for CPU
   image_size:   Input image width/height in pixels (224, 256, 384, etc.)
   batch_size:   Number of images per batch (16, 32, 64, etc.)
                 - Higher = faster but uses more memory
                 - Lower = slower but uses less memory
   num_epochs:   Number of training passes through entire dataset
   learning_rate: Step size for optimization (0.0001 to 0.1)
                 - Lower = slower, more stable
                 - Higher = faster, less stable
   weight_decay:  L2 regularization strength (prevents overfitting)
   train_split:   Proportion for training (0.7 to 0.9)
   num_workers:   Processes for data loading (0, 2, 4, etc.)
                 - 0 = no parallel loading
                 - 2-4 = recommended for fast loading


TUNING GUIDE:
─────────────

If model is OVERFITTING (high train acc, low val acc):
  → Increase weight_decay: 1e-4 → 1e-3
  → Decrease batch_size: 32 → 16
  → Add data augmentation (see README)

If training is TOO SLOW:
  → Increase batch_size: 16 → 32
  → Decrease image_size: 256 → 224
  → Increase num_workers: 0 → 2
  → Use GPU instead of CPU

If you get OUT OF MEMORY error:
  → Decrease batch_size: 32 → 8
  → Decrease image_size: 384 → 224
  → Set num_workers: 0

If model accuracy is LOW:
  → Increase num_epochs: 20 → 50
  → Decrease learning_rate: 0.001 → 0.0005
  → Ensure dataset has good quality images


EXAMPLE WORKFLOWS:
──────────────────

Workflow 1: Quick Testing (GPU)
  - Config: CONFIG_QUICK_TEST
  - Time: 5-10 minutes
  - Purpose: Verify everything works
  
  CONFIG = CONFIG_QUICK_TEST  # in train.py
  python train.py

Workflow 2: Production Training (GPU)
  - Config: CONFIG_HIGH_PERFORMANCE
  - Time: 1-2 hours
  - Purpose: Best possible model
  
  CONFIG = CONFIG_HIGH_PERFORMANCE  # in train.py
  python train.py

Workflow 3: Limited Resources (CPU/Old GPU)
  - Config: CONFIG_LIGHTWEIGHT
  - Time: 30-60 minutes
  - Purpose: Working model with less resources
  
  CONFIG = CONFIG_LIGHTWEIGHT  # in train.py
  python train.py

Workflow 4: Standard Training (GPU)
  - Config: CONFIG_BASIC
  - Time: 10-20 minutes
  - Purpose: Balanced quality and speed
  
  python train.py  # (CONFIG_BASIC is default)
"""


# ===========================
# DATACLASS VERSION (Optional, if using dataclasses)
# ===========================
try:
    from dataclasses import dataclass
    
    @dataclass
    class TrainingConfig:
        """Configuration class for easier type hints"""
        device: str = 'cuda'
        image_size: int = 224
        batch_size: int = 16
        num_epochs: int = 20
        learning_rate: float = 0.001
        weight_decay: float = 1e-4
        train_split: float = 0.8
        num_workers: int = 0
        
        def to_dict(self):
            """Convert to dictionary for use in code"""
            return {
                'device': self.device,
                'image_size': self.image_size,
                'batch_size': self.batch_size,
                'num_epochs': self.num_epochs,
                'learning_rate': self.learning_rate,
                'weight_decay': self.weight_decay,
                'train_split': self.train_split,
                'num_workers': self.num_workers,
            }
    
    # Usage in code:
    # config = TrainingConfig(batch_size=32, num_epochs=50)
    # CONFIG = config.to_dict()
    
except ImportError:
    # dataclasses not available, use dict instead
    pass


if __name__ == '__main__':
    print("""
    ╔══════════════════════════════════════════════════════╗
    ║       Training Configuration Options                ║
    ╠══════════════════════════════════════════════════════╣
    ║                                                      ║
    ║  CONFIG_BASIC                                        ║
    ║  └─ Standard training setup                          ║
    ║                                                      ║
    ║  CONFIG_LIGHTWEIGHT                                  ║
    ║  └─ For low-end GPUs or CPU                          ║
    ║                                                      ║
    ║  CONFIG_HIGH_PERFORMANCE                             ║
    ║  └─ For powerful GPUs                                ║
    ║                                                      ║
    ║  CONFIG_QUICK_TEST                                   ║
    ║  └─ For debugging (only 2 epochs)                    ║
    ║                                                      ║
    ║  See train.py to use different configs:              ║
    ║  CONFIG = CONFIG_LIGHTWEIGHT  # before training      ║
    ║                                                      ║
    ╚══════════════════════════════════════════════════════╝
    """)
    
    print("\nDefault Configuration (CONFIG_BASIC):")
    for key, value in CONFIG_BASIC.items():
        print(f"  {key:20s}: {value}")
