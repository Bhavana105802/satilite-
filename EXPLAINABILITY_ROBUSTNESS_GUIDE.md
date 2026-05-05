# 🔍 Explainability & Robustness Testing Guide

## Overview

This guide covers the new explainability and robustness testing modules that have been added to your project to address the weak areas:

- ✅ **Explainability**: Grad-CAM visualizations, feature importance analysis, decision explanations
- ✅ **Robustness**: Testing against 8+ perturbation types (blur, noise, compression, etc.)

---

## 📦 New Files Added

### 1. **explainability.py**
Provides model interpretability through:
- **Grad-CAM**: Visual activation maps showing what the model focuses on
- **Feature Importance**: Measures contribution of each branch (FFT, DCT, RGB)
- **Decision Explanations**: Human-readable prediction analysis

### 2. **robustness_test.py**
Tests model resilience with:
- Gaussian Noise
- Salt & Pepper Noise
- Gaussian Blur
- Motion Blur
- Brightness Changes
- Contrast Changes
- JPEG Compression
- Affine Transformations

### 3. **analyze_model.py**
Main pipeline integrating both explainability and robustness testing

---

## 🚀 Quick Start

### Option 1: Complete Analysis (Recommended)
```bash
python analyze_model.py --all
```

### Option 2: Explainability Only
```bash
python analyze_model.py --explain
```

### Option 3: Robustness Testing Only
```bash
python analyze_model.py --robustness
```

### Option 4: Specific Image Analysis
```bash
python analyze_model.py --explain --image path/to/image.jpg
```

---

## 📊 Output Files Generated

### Explainability Outputs:
- **feature_importance.png** - Bar chart showing FFT/DCT/RGB importance
- **grad_cam_visualization.png** - Activation maps for each branch
- Console output with detailed prediction explanation

### Robustness Outputs:
- **robustness_results.png** - 8 subplots showing accuracy vs perturbation intensity
- **robustness_comparison.png** - Average robustness across all perturbation types
- **robustness_report.json** - Detailed metrics for each perturbation

---

## 🔧 Usage Examples

### Example 1: Analyze Single Image
```python
from train import Model
from explainability import analyze_model_explainability
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Model().to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))

# Analyze specific image
results = analyze_model_explainability(
    model, 
    'path/to/image.jpg', 
    device
)
```

### Example 2: Run Robustness Tests
```python
from train import Model
from robustness_test import run_robustness_testing
import torch
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Model().to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))

# Get image paths
real_dir = 'external_test/real'
fake_dir = 'external_test/fake'

real_paths = []
fake_paths = []

for root, _, files in os.walk(real_dir):
    for f in files:
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            real_paths.append(os.path.join(root, f))

for root, _, files in os.walk(fake_dir):
    for f in files:
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            fake_paths.append(os.path.join(root, f))

all_paths = real_paths + fake_paths
all_labels = [0]*len(real_paths) + [1]*len(fake_paths)

# Run tests
results, report = run_robustness_testing(model, all_paths, all_labels, device)
```

### Example 3: Get Feature Importance
```python
from explainability import FeatureImportance
import torch

feat_imp = FeatureImportance(model, device)

# Generate prediction
output = model(fft_tensor, dct_tensor, rgb_tensor)

# Get importance scores
importances = feat_imp.perturbation_importance(
    fft_tensor, 
    dct_tensor, 
    rgb_tensor, 
    output,
    num_samples=20
)

print(importances)
# {'fft': 0.123, 'dct': 0.089, 'rgb': 0.156}
```

---

## 📈 Understanding Robustness Results

### Interpretation Guide:
- **High Robustness** (>90% avg accuracy): Model is very robust
- **Good Robustness** (80-90%): Model handles most perturbations well
- **Fair Robustness** (70-80%): Some perturbation types cause accuracy drop
- **Poor Robustness** (<70%): Model is vulnerable to perturbations

### Typical Results:
Your model should maintain >90% accuracy under:
- Light noise (std ≤ 0.1)
- Minor blur (kernel 3-5)
- Moderate brightness changes (±0.15)
- Light JPEG compression (quality ≥ 70)

### Focus Areas for Improvement:
If certain perturbations show low robustness:
1. Add that perturbation to training augmentations
2. Use adversarial training techniques
3. Increase regularization (dropout, weight decay)
4. Train with more augmented samples

---

## 🎯 Feature Importance Interpretation

### What Each Branch Does:
- **FFT Branch** (↑ importance):
  - Detects global frequency anomalies
  - Effective at finding synthetic patterns
  - Good for JPEG artifacts
  
- **DCT Branch** (↑ importance):
  - Analyzes local cosine basis components
  - Captures compression-related artifacts
  - Complements FFT analysis
  
- **RGB Branch** (↑ importance):
  - Direct spatial feature extraction
  - Detects texture inconsistencies
  - Captures color/lighting anomalies

### Balanced Importance:
Ideally, importance scores should be relatively balanced:
- FFT: ~0.10-0.15
- DCT: ~0.08-0.13
- RGB: ~0.12-0.18

If one branch dominates, consider:
- Adjusting loss weights
- Modifying architecture
- Adding branch-specific regularization

---

## 🔍 Grad-CAM Visualization Guide

The Grad-CAM outputs show:
1. **Original Image**: The input image
2. **FFT Grad-CAM**: Frequency domain attention
3. **DCT Grad-CAM**: Cosine domain attention
4. **Heatmap**: Raw activation intensity

### How to Interpret:
- **Red/Orange areas**: High model attention (important for prediction)
- **Blue/Green areas**: Low model attention (less important)
- **Bright spots**: Strong feature activation

### What to Look For:
- Does the model focus on suspicious areas?
- Are attention maps consistent with actual artifacts?
- Do different branches focus on different features?

---

## 📋 Command Line Reference

### Full Analysis
```bash
python analyze_model.py --all --model best_model.pth --data . --device cuda
```

### Specific Image Explainability
```bash
python analyze_model.py --explain --image test.jpg --model best_model.pth
```

### Robustness on Custom Dataset
```bash
python analyze_model.py --robustness --data /path/to/dataset --device cuda
```

### CPU Mode (for low-end GPUs)
```bash
python analyze_model.py --all --device cpu
```

---

## 🐛 Troubleshooting

### Issue: "No images found"
**Solution**: Ensure images are in `external_test/real` and `external_test/fake` directories

### Issue: CUDA out of memory
**Solution**: Reduce batch size in robustness_test.py (change `batch_size=16` to smaller value)

### Issue: Module not found error
**Solution**: Ensure all files are in the same directory as train.py

### Issue: Grad-CAM showing blank visualization
**Solution**: 
1. Verify model is properly loaded
2. Check that image path is correct
3. Ensure image format is supported (JPG, PNG)

---

## 📚 Integration with Training

To improve model performance based on findings:

### 1. If Robustness is Low:
```python
# Add perturbations to training transforms
transforms.Compose([
    transforms.GaussianBlur(kernel_size=5),  # Add blur
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2)
    ], p=0.5),
    # ... existing transforms
])
```

### 2. If Feature Importance is Imbalanced:
```python
# Adjust loss weighting
class WeightedLoss(nn.Module):
    def forward(self, fft_features, dct_features, rgb_features, target):
        loss_fft = compute_loss(fft_branch, target)
        loss_dct = compute_loss(dct_branch, target)
        loss_rgb = compute_loss(rgb_branch, target)
        
        return 1.0*loss_fft + 1.0*loss_dct + 1.2*loss_rgb  # Weight RGB more
```

### 3. If Interpretability is Weak:
```python
# Add attention layers to make decisions more transparent
class AttentionModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels//16, 1),
            nn.ReLU(),
            nn.Conv2d(channels//16, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return x * self.attention(x)
```

---

## 📊 Expected Metrics

For a well-trained model on satellite fake detection:

| Metric | Expected Value |
|--------|---|
| Clean Accuracy | >95% |
| Average Robustness | >85% |
| Light Noise Robustness | >90% |
| Heavy Noise Robustness | >70% |
| Blur Robustness | >80% |
| Explanation Consistency | >80% |

---

## 🎓 Next Steps

1. **Run comprehensive analysis** to establish baseline
2. **Identify weak areas** from robustness report
3. **Augment training data** for problematic perturbations
4. **Retrain model** with improvements
5. **Compare results** with previous analysis
6. **Iterate** until metrics meet targets

---

## 📝 Notes

- Robustness testing is computationally intensive (may take 30+ minutes)
- For quick testing, reduce dataset size or intensities
- Store results for comparison tracking
- Consider version control for model iterations
- Document changes and improvements made based on analysis

---

**Last Updated**: April 2026
**Author**: Model Analysis Team
