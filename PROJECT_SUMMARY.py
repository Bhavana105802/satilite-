"""
═══════════════════════════════════════════════════════════════════
   SATELLITE IMAGE FAKE DETECTION - COMPLETE PROJECT SUMMARY
═══════════════════════════════════════════════════════════════════

Project: PyTorch Deep Learning Model for Satellite Image Fake Detection
Dataset: RSFAKE-1M subset (Real & Fake satellite images)
Framework: PyTorch with CUDA GPU support
Model: Dual-Branch CNN (FFT + DCT + RGB)

═══════════════════════════════════════════════════════════════════
"""

# ===========================
# 📦 INSTALLED FILES
# ===========================

FILES_CREATED = {
    "Core Scripts": {
        "train.py": "Main training script (~750 lines)",
        "inference.py": "Prediction/inference script (~350 lines)",
        "visualize.py": "Feature visualization tools (~400 lines)",
        "test_utils.py": "Testing and debugging utilities (~400 lines)",
    },
    
    "Configuration": {
        "config_templates.py": "Pre-configured setup templates (~300 lines)",
        "requirements.txt": "Python package dependencies (8 packages)",
    },
    
    "Documentation": {
        "README.md": "Complete documentation with examples",
        "FILES.md": "Detailed file structure and descriptions",
        "QUICKSTART.py": "Step-by-step quick start guide",
        "INSTALLATION.txt": "Installation instructions (this file)",
    },
}

# ===========================
# 🚀 QUICK START COMMANDS
# ===========================

QUICK_START = """
┌─────────────────────────────────────────────────────────────┐
│                    QUICK START (3 STEPS)                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  STEP 1: Install Dependencies (5 minutes)                   │
│  ─────────────────────────────────────────                  │
│  $ pip install -r requirements.txt                          │
│                                                              │
│  STEP 2: Verify Setup (Optional but recommended)            │
│  ─────────────────────────────────────────────              │
│  $ python test_utils.py --all                               │
│                                                              │
│  STEP 3: Train Model                                        │
│  ──────────────────                                         │
│  $ python train.py                                          │
│                                                              │
│  Training will:                                             │
│  ✓ Load images from real/ and fake/ directories             │
│  ✓ Preprocess with FFT and DCT                              │
│  ✓ Train dual-branch model (20 epochs)                      │
│  ✓ Save best model weights                                  │
│  ✓ Generate training curves                                 │
│                                                              │
│  Output Files Created:                                      │
│  • best_model.pth (best weights)                            │
│  • final_model.pth (final weights)                          │
│  • checkpoint.pth (full checkpoint)                         │
│  • training_history.png (loss/accuracy curves)              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# 📊 AFTER TRAINING
# ===========================

AFTER_TRAINING = """
┌─────────────────────────────────────────────────────────────┐
│              WHAT TO DO AFTER TRAINING                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. Test on Single Image                                    │
│     $ python inference.py --image path/to/image.jpg         │
│                                                              │
│  2. Batch Test on Multiple Images                           │
│     $ python inference.py --directory path/to/images/       │
│                                                              │
│  3. Visualize Model Features                                │
│     $ python visualize.py --visualize image.jpg             │
│                                                              │
│  4. Compare Real vs Fake                                    │
│     $ python visualize.py --compare real.jpg fake.jpg       │
│                                                              │
│  5. View Model Architecture                                 │
│     $ python visualize.py --model-summary                   │
│                                                              │
│  6. Check Training Results                                  │
│     • Open training_history.png (loss/accuracy curves)      │
│     • Inspect console output (accuracy percentages)         │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# 🏗️ MODEL ARCHITECTURE
# ===========================

ARCHITECTURE = """
┌─────────────────────────────────────────────────────────────┐
│               MODEL ARCHITECTURE OVERVIEW                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  INPUT IMAGE (224 × 224 × 3)                                │
│           │                                                 │
│  ┌────────┼────────┐                                        │
│  │        │        │                                        │
│  ▼        ▼        ▼                                        │
│ FFT     DCT      RGB                                        │
│Branch   Branch   Branch                                     │
│  │        │        │                                        │
│  │    Preprocessing  │                                      │
│  │    FFT Spectrum   │                                      │
│  │    DCT Spectrum   │                                      │
│  │        │        │                                        │
│  │   CONVOLUTIONAL BLOCKS (Each Branch)                     │
│  │   ├─ Conv2d(1/3→32, kernel=3)                            │
│  │   ├─ BatchNorm                                           │
│  │   ├─ ReLU                                                │
│  │   ├─ MaxPool2d(2,2)                                      │
│  │   │ (Repeated 4× with increasing filters)                │
│  │   └─ AdaptiveAvgPool2d(7,7)                              │
│  │        │        │                                        │
│  └────────┼────────┘                                        │
│           │                                                 │
│      FEATURE FUSION                                         │
│      Concatenate all 3 branches                             │
│      Total: 256×7×7×3 = 37,632 dimensions                   │
│           │                                                 │
│      CLASSIFIER (Fully Connected)                           │
│      ├─ Dense 37632 → 1024 (Dropout: 0.3)                   │
│      ├─ Dense 1024 → 512 (Dropout: 0.3)                     │
│      ├─ Dense 512 → 256 (Dropout: 0.2)                      │
│      ├─ Dense 256 → 128                                     │
│      └─ Dense 128 → 2 (Output: Real/Fake)                   │
│           │                                                 │
│      OUTPUT: [Real_Prob, Fake_Prob]                         │
│           │                                                 │
│   Prediction: Real (0) or Fake (1)                          │
│                                                              │
│  TOTAL PARAMETERS: ~40 Million                              │
│  GPU MEMORY: 2-8 GB (depending on config)                   │
│                                                              │
└─────────────────────────────────────────────────────────────┘


KEY DESIGN DECISIONS:
────────────────────
✓ FFT Branch: Captures global frequency patterns
✓ DCT Branch: Captures local frequency variations  
✓ RGB Branch: Captures spatial/color information
✓ Dual-branch fusion: Combines multiple representations
✓ Batch normalization: Faster training, better generalization
✓ Dropout layers: Prevents overfitting
✓ Adaptive pooling: Flexible input sizes
"""

# ===========================
# 🎯 KEY FEATURES
# ===========================

FEATURES = """
┌─────────────────────────────────────────────────────────────┐
│                    KEY FEATURES                            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ ✨ CORE FUNCTIONALITY                                       │
│  • Dual-branch CNN architecture (FFT + DCT)                 │
│  • GPU/CUDA acceleration (automatic fallback to CPU)        │
│  • Binary classification (Real vs Fake)                     │
│  • Batch training with configurable size                    │
│  • Automatic train/val split (80/20)                        │
│                                                              │
│ 📊 LEARNING FEATURES                                        │
│  • Cross-entropy loss with ground truth labels              │
│  • Adam optimizer with L2 regularization                    │
│  • Learning rate scheduling (exponential decay)             │
│  • Batch normalization for stable training                  │
│  • Dropout for regularization                               │
│                                                              │
│ 🔍 PREPROCESSING                                            │
│  • Image resizing to 224×224 (configurable)                 │
│  • FFT spectrum extraction with log scaling                 │
│  • DCT coefficient extraction                               │
│  • Normalization to [0, 1] range                            │
│  • Grayscale conversion for spectral analysis               │
│                                                              │
│ 💾 CHECKPOINTING & SAVING                                   │
│  • Best model saving during training                        │
│  • Full checkpoint with optimizer state                     │
│  • Training history tracking                                │
│  • Reproducibility with seed setting                        │
│                                                              │
│ 🎨 VISUALIZATION & ANALYSIS                                 │
│  • FFT/DCT spectrum visualization                           │
│  • Reality vs fake comparison plots                         │
│  • Frequency distribution histograms                        │
│  • Training curves (loss + accuracy)                        │
│  • Feature difference analysis                              │
│                                                              │
│ 🧪 TESTING & VALIDATION                                     │
│  • Comprehensive system checks                              │
│  • Dataset statistics                                       │
│  • Model architecture verification                          │
│  • Data loading pipeline testing                            │
│  • Save/load functionality testing                          │
│                                                              │
│ 🚀 INFERENCE MODES                                          │
│  • Single image prediction                                  │
│  • Batch processing                                         │
│  • Interactive mode                                         │
│  • Confidence scoring                                       │
│  • Probability outputs for both classes                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# ⚙️ CONFIGURATION OPTIONS
# ===========================

CONFIG_OPTIONS = """
┌─────────────────────────────────────────────────────────────┐
│            CONFIGURATION OPTIONS (edit in train.py)         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  CONFIG = {                                                 │
│    'device': 'cuda',           # 'cuda' or 'cpu'            │
│    'image_size': 224,          # Input size (224, 256, 384) │
│    'batch_size': 16,           # Batch size (4, 8, 16, 32)  │
│    'num_epochs': 20,           # Training passes (10-100)   │
│    'learning_rate': 0.001,     # Learning step (0.0001-0.1) │
│    'weight_decay': 1e-4,       # L2 regularization          │
│    'train_split': 0.8,         # Train percentage (0.7-0.9) │
│    'num_workers': 0,           # Data loaders (0, 2, 4)     │
│  }                                                           │
│                                                              │
│ PRE-CONFIGURED SETUPS (in config_templates.py):             │
│                                                              │
│  • CONFIG_BASIC              - Standard setup               │
│  • CONFIG_LIGHTWEIGHT        - Low-resource setup           │
│  • CONFIG_HIGH_PERFORMANCE   - High-end GPU setup           │
│  • CONFIG_QUICK_TEST         - Quick debugging (2 epochs)   │
│                                                              │
│ HOW TO USE ALTERNATIVE CONFIG:                              │
│                                                              │
│  In train.py, replace:                                      │
│    CONFIG = { ... }                                         │
│  With:                                                      │
│    CONFIG = CONFIG_LIGHTWEIGHT  # or any other preset       │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# 📋 FILE DESCRIPTIONS
# ===========================

FILE_DETAILS = """
┌─────────────────────────────────────────────────────────────┐
│           DETAILED FILE DESCRIPTIONS                        │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ 📝 train.py (Main Training Script)                           │
│ ───────────────────────────────────                          │
│  Lines: ~750                                                │
│  Purpose: Train the dual-branch model                       │
│  Contains:                                                  │
│   • Configuration (CONFIG dictionary)                       │
│   • SatelliteImageDataset class                             │
│   • FFT preprocessing function                              │
│   • DCT preprocessing function                              │
│   • DualBranchFakeDetector model class                      │
│   • Training loop function                                  │
│   • Validation loop function                                │
│   • Main execution function                                 │
│   • Visualization function                                  │
│  Usage: python train.py                                     │
│  Output: best_model.pth, training_history.png               │
│                                                              │
│ 🔮 inference.py (Inference Script)                           │
│ ──────────────────────────────────                           │
│  Lines: ~350                                                │
│  Purpose: Make predictions on new images                    │
│  Contains:                                                  │
│   • FFT/DCT preprocessing (copied from train.py)            │
│   • DualBranchFakeDetector model (same as train.py)         │
│   • ImageFakeDetector class (wrapper for inference)         │
│   • Single/batch prediction methods                         │
│   • Command-line interface                                  │
│   • Interactive mode                                        │
│  Usage:                                                     │
│   python inference.py --image path/to/image.jpg             │
│   python inference.py --directory path/to/images/           │
│   python inference.py (interactive)                         │
│  Output: Predictions with confidence scores                 │
│                                                              │
│ 🎨 visualize.py (Visualization Tools)                        │
│ ────────────────────────────────────                         │
│  Lines: ~400                                                │
│  Purpose: Visualize features and analyze predictions        │
│  Contains:                                                  │
│   • FFT/DCT preprocessing functions                         │
│   • visualize_features() - Single image analysis             │
│   • compare_real_vs_fake() - Side-by-side comparison        │
│   • print_model_summary() - Architecture details             │
│   • Matplotlib visualization                                │
│   • Statistics computation                                  │
│  Usage:                                                     │
│   python visualize.py --visualize image.jpg                 │
│   python visualize.py --compare real.jpg fake.jpg           │
│   python visualize.py --model-summary                       │
│  Output: PNG images with visualizations                     │
│                                                              │
│ 🧪 test_utils.py (Testing Utilities)                         │
│ ────────────────────────────────────                         │
│  Lines: ~400                                                │
│  Purpose: Quick system validation                           │
│  Contains:                                                  │
│   • get_dataset_stats() - Dataset information                │
│   • test_model_architecture() - Model creation test          │
│   • test_data_loading() - Data pipeline test                 │
│   • test_model_save_load() - Save/load test                  │
│   • quick_check() - Run all tests                            │
│   • Detailed error checking                                 │
│  Usage: python test_utils.py --all                          │
│  Output: Console output with pass/fail results              │
│                                                              │
│ ⚙️  config_templates.py (Configuration)                      │
│ ──────────────────────────────────────                       │
│  Lines: ~300                                                │
│  Purpose: Pre-configured training setups                    │
│  Contains:                                                  │
│   • CONFIG_BASIC - Standard setup                           │
│   • CONFIG_LIGHTWEIGHT - Low-resource                       │
│   • CONFIG_HIGH_PERFORMANCE - High-end GPU                  │
│   • CONFIG_QUICK_TEST - Quick testing                       │
│   • Documentation for each config                           │
│   • Tuning guide                                            │
│   • Example workflows                                       │
│  Usage: Copy desired config to train.py                     │
│  Output: Configuration dictionary                           │
│                                                              │
│ 📦 requirements.txt (Dependencies)                           │
│ ─────────────────────────────────                            │
│  Purpose: Python package requirements                       │
│  Contains:                                                  │
│   • torch ≥1.9.0                                            │
│   • torchvision ≥0.10.0                                     │
│   • numpy ≥1.19.0                                           │
│   • scipy ≥1.5.0                                            │
│   • scikit-learn ≥0.24.0                                    │
│   • Pillow ≥8.0.0                                           │
│   • matplotlib ≥3.3.0                                       │
│   • tqdm ≥4.50.0                                            │
│  Usage: pip install -r requirements.txt                     │
│                                                              │
│ 📖 README.md (Documentation)                                │
│ ──────────────────────────────                               │
│  Purpose: Complete project documentation                    │
│  Contains: Installation, training, inference, examples      │
│                                                              │
│ 📋 FILES.md (File Structure)                                 │
│ ─────────────────────────────                                │
│  Purpose: Detailed file descriptions and structure          │
│                                                              │
│ ⚡ QUICKSTART.py (Quick Start Guide)                         │
│ ────────────────────────────────────                         │
│  Purpose: Step-by-step guide for beginners                  │
│                                                              │
│ 📝 real/ (Your Data)                                         │
│ ────────────────                                             │
│  Purpose: Directory for real satellite images               │
│  Expected: .jpg, .png, .jpeg files                          │
│                                                              │
│ 📝 fake/ (Your Data)                                         │
│ ────────────────                                             │
│  Purpose: Directory for fake satellite images               │
│  Expected: .jpg, .png, .jpeg files                          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# 🔧 TROUBLESHOOTING GUIDE
# ===========================

TROUBLESHOOTING = """
┌─────────────────────────────────────────────────────────────┐
│            COMMON ISSUES & SOLUTIONS                        │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ ❌ "ImportError: No module named 'torch'"                   │
│    Solution: pip install -r requirements.txt                │
│                                                              │
│ ❌ "CUDA out of memory"                                     │
│    Solution: Reduce batch_size in train.py                  │
│             CONFIG['batch_size'] = 8  # or lower            │
│                                                              │
│ ❌ "No images found in dataset"                             │
│    Solution: Verify directory structure:                    │
│             dataset/                                        │
│             ├── real/  (with .jpg, .png files)              │
│             └── fake/  (with .jpg, .png files)              │
│                                                              │
│ ❌ "GPU not detected / CUDA not available"                  │
│    Solution: Install correct PyTorch version:               │
│             pip install torch torchvision --index-url \\    │
│             https://download.pytorch.org/whl/cu118          │
│                                                              │
│ ❌ "Model accuracy is very low"                             │
│    Solution:                                                │
│             • Increase training epochs: 20 → 50             │
│             • Use better quality images                     │
│             • Verify labels are correct (real/fake)         │
│             • Check image preprocessing                     │
│                                                              │
│ ❌ "Training is very slow"                                  │
│    Solution:                                                │
│             • Use GPU instead of CPU                        │
│             • Reduce image size: 224 → 128                  │
│             • Increase num_workers: 0 → 2                   │
│             • Reduce batch size: 16 → 4                     │
│                                                              │
│ ❌ "Model is overfitting (train acc ≠ val acc)"             │
│    Solution:                                                │
│             • Increase weight_decay: 1e-4 → 1e-3            │
│             • Add data augmentation                         │
│             • Increase dropout values                       │
│             • Use more training data                        │
│                                                              │
│ ❌ "Data loading is stuck/very slow"                        │
│    Solution: Increase num_workers:                          │
│             CONFIG['num_workers'] = 2 or 4                  │
│             (Default 0 means no parallelization)            │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# 📈 EXPECTED PERFORMANCE
# ===========================

PERFORMANCE = """
┌─────────────────────────────────────────────────────────────┐
│           EXPECTED TRAINING PERFORMANCE                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ TIMING (for 1000 images, 20 epochs):                        │
│ ────────────────────────────────────                         │
│  • CPU (Slow): 2-4 hours                                    │
│  • GPU (GTX 1660): 15-30 minutes                            │
│  • GPU (RTX 3080): 5-10 minutes                             │
│  • GPU (RTX 4090): 2-5 minutes                              │
│                                                              │
│ ACCURACY:                                                   │
│ ────────                                                    │
│  • Initial (epoch 1): ~50-70%                               │
│  • Mid training (epoch 10): ~75-85%                         │
│  • Final (epoch 20): ~85-95%+                               │
│                                                              │
│ (Accuracy depends on dataset quality and size)              │
│                                                              │
│ MEMORY USAGE:                                               │
│ ─────────────                                                │
│  • Model weights: ~160 MB                                   │
│  • Batch processing (bs=16): 3-5 GB                         │
│  • Peak VRAM: 4-8 GB                                        │
│                                                              │
│ LOSS PROGRESSION:                                           │
│ ────────────────                                             │
│  • Initial loss: ~0.7 (CrossEntropy)                        │
│  • Mid training: ~0.3-0.5                                   │
│  • Final loss: ~0.1-0.3                                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# ✅ NEXT STEPS
# ===========================

NEXT_STEPS = """
┌─────────────────────────────────────────────────────────────┐
│                   NEXT STEPS AFTER SETUP                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  1. ✅ Installation (5 minutes)                              │
│     pip install -r requirements.txt                         │
│                                                              │
│  2. ✅ System Check (5 minutes)                              │
│     python test_utils.py --all                              │
│                                                              │
│  3. ✅ Start Training (10-30 minutes depending on GPU)      │
│     python train.py                                         │
│                                                              │
│  4. ✅ Analyze Results (5 minutes)                           │
│     • View training_history.png                             │
│     • Check model accuracy                                  │
│     • Review best_model.pth file size (~160 MB)             │
│                                                              │
│  5. ✅ Test Predictions (5 minutes)                          │
│     python inference.py --image path/to/test_image.jpg      │
│                                                              │
│  6. ✅ Visualize Features (10 minutes)                       │
│     python visualize.py --visualize path/to/image.jpg       │
│                                                              │
│  7. 🚀 Deploy to Production                                  │
│     • Use best_model.pth for inference                      │
│     • Create Flask/FastAPI endpoint                         │
│     • Or use ONNX export                                    │
│                                                              │
│  8. 🔬 Further Improvements                                 │
│     • Add data augmentation                                 │
│     • Try different architectures                           │
│     • Tune hyperparameters                                  │
│     • Increase training data                                │
│     • Fine-tune on domain-specific data                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# 🎓 LEARNING RESOURCES
# ===========================

LEARNING_RESOURCES = """
┌─────────────────────────────────────────────────────────────┐
│           LEARNING RESOURCES & REFERENCES                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ 📚 DOCUMENTATION                                            │
│    • README.md - Complete project documentation             │
│    • FILES.md - Detailed file descriptions                  │
│    • QUICKSTART.py - Step-by-step guide                     │
│    • Inline code comments in all Python files               │
│                                                              │
│ 🔗 ONLINE RESOURCES                                         │
│    • PyTorch Official: https://pytorch.org/                 │
│    • FFT Tutorial: https://en.wikipedia.org/wiki/FFT        │
│    • DCT Tutorial: https://en.wikipedia.org/wiki/DCT        │
│    • Deep Learning: http://cs231n.github.io/                │
│                                                              │
│ 💡 CONCEPTS TO LEARN                                        │
│    • Convolutional Neural Networks (CNN)                    │
│    • Fast Fourier Transform (FFT)                           │
│    • Discrete Cosine Transform (DCT)                        │
│    • Transfer Learning                                      │
│    • Batch Normalization                                    │
│    • Dropout Regularization                                 │
│    • Cross-Entropy Loss                                     │
│    • Gradient Descent & Backpropagation                     │
│                                                              │
│ 🛠️  TOOLS TO EXPLORE                                       │
│    • TensorBoard for visualization                          │
│    • Jupyter notebooks for experimentation                  │
│    • TorchViz for model visualization                       │
│    • ONNX for model export                                  │
│    • FastAPI for deployment                                │
│                                                              │
└─────────────────────────────────────────────────────────────┘
"""

# ===========================
# PRINT SUMMARY
# ===========================

if __name__ == '__main__':
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║   🛰️  SATELLITE IMAGE FAKE DETECTION - PROJECT COMPLETE! 🛰️      ║
║                                                                   ║
║              Dual-Branch Deep Learning Model                      ║
║              (FFT + DCT + RGB Architecture)                       ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
    """)
    
    print(QUICK_START)
    print(AFTER_TRAINING)
    print(ARCHITECTURE)
    print(FEATURES)
    print(CONFIG_OPTIONS)
    print(FILE_DETAILS)
    print(TROUBLESHOOTING)
    print(PERFORMANCE)
    print(NEXT_STEPS)
    print(LEARNING_RESOURCES)
    
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║                     PROJECT SUMMARY                              ║
├───────────────────────────────────────────────────────────────────┤
║                                                                   ║
║  ✨ CREATED FILES: 11 Python/Markdown files                       ║
║  📦 TOTAL SIZE: ~3500 lines of production-ready code             ║
║  ⚙️  CONFIGURATION: 4 pre-configured setups                       ║
║  📊 MODEL: ~40M parameters, ~160 MB file size                     ║
║  🚀 GPU SUPPORT: CUDA/CPU automatic detection                     ║
║                                                                   ║
║  ✅ INSTALLATION: 5 minutes                                       ║
║  ✅ TRAINING: 10-30 minutes (GPU)                                 ║
║  ✅ INFERENCE: Real-time or batch                                 ║
║                                                                   ║
║  📚 DOCUMENTATION: Complete (README, FILES, QUICKSTART)           ║
║  🧪 TESTING: Comprehensive utilities included                     ║
║  🎨 VISUALIZATION: FFT/DCT feature analysis                       ║
║                                                                   ║
═════════════════════════════════════════════════════════════════════

START HERE:
────────────

1. $ pip install -r requirements.txt
2. $ python test_utils.py --all
3. $ python train.py

For detailed instructions:
• See README.md for complete documentation
• Run QUICKSTART.py for step-by-step guide
• Check FILES.md for file descriptions
• Run test_utils.py --all to verify setup

═════════════════════════════════════════════════════════════════════

Happy Learning! 🚀
    """)
