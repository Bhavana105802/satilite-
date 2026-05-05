# Satellite Image Fake Detection - Dual Branch Deep Learning Model

A PyTorch-based deep learning model for detecting fake satellite images using dual-branch architecture combining FFT (Fast Fourier Transform) and DCT (Discrete Cosine Transform) frequency features.

## 🎯 Overview

This project implements a **Dual-Branch Neural Network** for satellite image fake detection:
- **FFT Branch**: Extracts frequency domain features using Fast Fourier Transform
- **DCT Branch**: Extracts frequency domain features using Discrete Cosine Transform  
- **RGB Branch**: Extracts spatial features from original images
- **Fusion & Classification**: Concatenates all features for binary classification

## 📁 Dataset Structure

```
dataset/
├── real/          # Real satellite images
├── fake/          # Fake/synthetic satellite images
├── train.py       # Training script
├── inference.py   # Inference script
├── visualize.py   # Visualization tools
└── requirements.txt
```

## 🛠️ Installation

1. **Clone/Setup project**
```bash
cd dataset
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install torch torchvision scipy scikit-learn pillow matplotlib tqdm
```

3. **Check GPU availability**
```bash
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}')"
```

If GPU is not available but you have an NVIDIA GPU:
```bash
# Check PyTorch CUDA version
python -c "import torch; print('PyTorch CUDA:', torch.version.cuda)"

# If it shows 'None', install CUDA-enabled PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Then verify
python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}')"
```

## 📊 Training

### Basic Training
```bash
python train.py
```

### Configuration
Edit `CONFIG` dictionary in `train.py` to customize:
- `image_size`: Input image dimensions (default: 224x224)
- `batch_size`: Training batch size (default: 16)
- `num_epochs`: Number of training epochs (default: 20)
- `learning_rate`: Initial learning rate (default: 0.001)
- `num_workers`: Data loading workers (default: 0)

### What happens during training:
1. **Data Loading**: Automatically splits data into 80% train / 20% validation
2. **Preprocessing**: Each image is processed through:
   - FFT spectrum extraction
   - DCT spectrum extraction
   - RGB normalization
3. **Training Loop**: 
   - Forward pass through dual branches
   - Feature fusion and classification
   - Backpropagation with cross-entropy loss
   - Adam optimizer with learning rate scheduling
4. **Validation**: Accuracy and loss evaluated on validation set
5. **Model Saving**:
   - `best_model.pth`: Weights with best validation accuracy
   - `checkpoint.pth`: Full checkpoint for resuming training
   - `final_model.pth`: Final model weights
   - `training_history.png`: Loss and accuracy curves

## 🔮 Inference

### Single Image Prediction
```bash
python inference.py --image path/to/image.jpg
```

### Batch Prediction
```bash
python inference.py --directory path/to/images/
```

### Interactive Mode
```bash
python inference.py
# Then enter image paths when prompted
```

### Output
```
Image: sample.jpg
  Prediction: Fake
  Confidence: 95.32%
  Real probability: 4.68%
  Fake probability: 95.32%
```

## 🎨 Visualization & Analysis

### Visualize Image Features
```bash
python visualize.py --visualize path/to/image.jpg --output features.png
```

Shows:
- Original RGB image
- FFT magnitude spectrum
- DCT spectrum
- Frequency distributions
- Grayscale version

### Compare Real vs Fake
```bash
python visualize.py --compare path/to/real.jpg path/to/fake.jpg --output comparison.png
```

Produces side-by-side comparison showing:
- Original images
- FFT/DCT spectra
- Feature distributions
- Numerical differences

### Model Architecture Summary
```bash
python visualize.py --model-summary
```

Displays:
- Complete model architecture
- Total parameter count
- Breakdown by branch

## 🏗️ Model Architecture

### Dual-Branch Design

```
Input Image (224x224x3)
│
├─────────────────┬──────────────────┬─────────────────┐
│                 │                  │                 │
▼                 ▼                  ▼                 ▼
[FFT]          [DCT]            [RGB]
Preprocessing   Preprocessing    Normalization
│                 │                  │
▼                 ▼                  ▼
[Conv Block]   [Conv Block]    [Conv Block]
32→64→128→256  32→64→128→256   32→64→128→256
(MaxPool)      (MaxPool)       (MaxPool)
│                 │                  │
└─────────────────┴──────────────────┘
         Feature Vectors
              │
              ▼
         [Concatenate]
         (37632 dims)
              │
              ▼
        [Classifier]
        1024 → 512 → 256 → 128 → 2
        (12544 × 3 connections)
              │
              ▼
        [Output]
        [Real / Fake]
```

### Block Specifications

**Convolutional Block (each branch):**
- Conv2d(in_ch, out_ch, kernel=3, padding=1)
- BatchNorm2d
- ReLU
- MaxPool2d(2,2)

**Classifier:**
- Fully Connected: 25088 → 1024 (Dropout: 0.3)
- Fully Connected: 1024 → 512 (Dropout: 0.3)
- Fully Connected: 512 → 256 (Dropout: 0.2)
- Fully Connected: 256 → 128
- Fully Connected: 128 → 2 (Output)

**Total Parameters:** ~40 Million (exact count varies)

## 📈 Training Tips

1. **Data Imbalance**: If dataset is imbalanced, use weighted loss:
   ```python
   weights = torch.tensor([minority_count, majority_count]/total)
   criterion = nn.CrossEntropyLoss(weight=weights)
   ```

2. **Small Dataset**: Use data augmentation:
   ```python
   transform = transforms.Compose([
       transforms.RandomHorizontalFlip(),
       transforms.RandomRotation(10),
       transforms.ColorJitter(brightness=0.2),
   ])
   ```

3. **GPU Memory**: Reduce batch size if OOM errors:
   ```python
   CONFIG['batch_size'] = 8  # or lower
   ```

4. **Faster Training**: Reduce epochs initially:
   ```python
   CONFIG['num_epochs'] = 5  # test run
   ```

## � Cross-Dataset Generalization (VERY STRONG)

Train on one dataset and test on a different dataset to demonstrate true generalization.

- **Example:**
  - Train: `RSFAKE-1M`
  - Test: `DiffusionForensics`

- **Why it matters:**
  - Shows the model is learning real cross-domain artifacts rather than dataset-specific noise
  - Makes your results much stronger for reviewers and research presentations
  - Helps identify whether the model overfits to one dataset or can generalize to unseen sources

- **How to evaluate:**
  1. Keep a second dataset separate from training and validation.
  2. Train the model only on the first dataset.
  3. Run inference on the second dataset using:
     ```bash
     python inference.py --directory path/to/diffusionforensics/
     ```
  4. Report accuracy, precision, recall, and confusion matrix on the second dataset.

- **Bonus:** If you want, create a `test/real` and `test/fake` folder and compute final metrics on that held-out dataset.

## �🔧 Customization

### Use Only FFT+DCT (No RGB)
Edit `DualBranchFakeDetector.forward()`:
```python
# Instead of concatenating all three:
merged_features = torch.cat([fft_features, dct_features], dim=1)
```

Also update feature_size:
```python
feature_size = 256 * 7 * 7 * 2  # Only FFT and DCT
```

### Different Image Size
```python
CONFIG['image_size'] = 256  # or 384, etc.
```

### Adjust Model Depth
Modify conv layers in branches:
```python
nn.Conv2d(64, 128, kernel_size=5, padding=2),  # Larger kernel
nn.Conv2d(128, 256, kernel_size=3, padding=1),
```

## 💾 Saving/Loading Models

### Save Model
```python
torch.save(model.state_dict(), 'my_model.pth')
```

### Load Model
```python
model = DualBranchFakeDetector()
model.load_state_dict(torch.load('my_model.pth', map_location='cpu'))
model.eval()
```

### Save Complete Checkpoint
```python
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'config': CONFIG,
    'history': history
}, 'checkpoint.pth')
```

## 📊 Performance Metrics

The model tracks:
- **Training Loss**: Cross-entropy loss on training set
- **Training Accuracy**: Percentage correct on training set
- **Validation Loss**: Cross-entropy loss on validation set
- **Validation Accuracy**: Percentage correct on validation set
- **Learning Rate**: Decayed over time by scheduler

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA out of memory | Reduce `batch_size` to 8 or 4 |
| No images found | Check real/ and fake/ directories exist |
| GPU not detected | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118` |
| Slow data loading | Increase `num_workers` to 2-4 |
| Model overfitting | Increase dropout, add data augmentation |

## 📚 References

- **FFT**: Fast Fourier Transform for frequency analysis
- **DCT**: Discrete Cosine Transform for frequency analysis
- **PyTorch**: https://pytorch.org/
- **RSFAKE-1M**: Satellite image fake detection dataset

## ✨ Features

✅ Dual-branch architecture (FFT + DCT)  
✅ GPU/CUDA support  
✅ Automatic train/val split  
✅ Model checkpointing  
✅ Learning rate scheduling  
✅ Batch normalization & dropout  
✅ Feature visualization  
✅ Image comparison analysis  
✅ Single & batch inference  
✅ Clean, modular code  

## 📝 License

This project is for educational purposes. Use freely for learning and research.

## 👨‍🎓 Student Project Notes

- Simple architecture for learning
- Well-commented code
- Easy to modify and experiment
- Comprehensive documentation
- Visualization tools included

---

**Happy Learning! 🚀**
