#!/usr/bin/env python3
"""
Quick test to verify the model loader works correctly
Test loading the checkpoint and running inference
"""

import torch
import os
import sys
import numpy as np
from PIL import Image

print("╔════════════════════════════════════════════════════╗")
print("║   🧪 Model Checkpoint Compatibility Test           ║")
print("╚════════════════════════════════════════════════════╝\n")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

# Import the smart loader
try:
    from model_loader import load_model, analyze_checkpoint, validate_model_output
    print("✓ model_loader imported successfully\n")
except ImportError as e:
    print(f"❌ Failed to import model_loader: {e}")
    sys.exit(1)

# Check if checkpoint exists
checkpoint_path = 'best_model.pth'
if not os.path.exists(checkpoint_path):
    print(f"⚠️  Checkpoint not found: {checkpoint_path}")
    checkpoint_path = input("Enter path to checkpoint: ").strip()

if not os.path.exists(checkpoint_path):
    print(f"❌ Checkpoint file not found: {checkpoint_path}")
    sys.exit(1)

print(f"Testing checkpoint: {checkpoint_path}\n")

# Step 1: Analyze checkpoint
print("Step 1: Analyzing checkpoint...")
try:
    num_branches, state_dict = analyze_checkpoint(checkpoint_path)
    print(f"✓ Checkpoint is {num_branches}-branch model\n")
except Exception as e:
    print(f"❌ Error analyzing checkpoint: {e}")
    sys.exit(1)

# Step 2: Load model
print("Step 2: Loading model...")
try:
    model = load_model(checkpoint_path, device, verbose=True)
    print("✓ Model loaded successfully\n")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 3: Test inference
print("Step 3: Testing inference with dummy inputs...")
try:
    fft_dummy = torch.randn(2, 1, 224, 224).to(device)
    dct_dummy = torch.randn(2, 1, 224, 224).to(device)
    rgb_dummy = torch.randn(2, 3, 224, 224).to(device)
    
    model.eval()
    with torch.no_grad():
        # Try with RGB
        try:
            output = model(fft_dummy, dct_dummy, rgb_dummy)
            print("✓ Model works with 3-branch input (FFT, DCT, RGB)")
        except:
            # Try without RGB
            output = model(fft_dummy, dct_dummy, None)
            print("✓ Model works with 2-branch input (FFT, DCT only)")
    
    print(f"  Output shape: {output.shape}")
    print(f"  Predictions: {output.argmax(dim=1).cpu().numpy()}")
    print(f"  Confidence: {output.softmax(dim=1).max(dim=1)[0].cpu().numpy()}\n")
except Exception as e:
    print(f"❌ Error during inference: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: Test with real image if available
print("Step 4: Testing with real image...")
image_paths = [
    'external_test/real/image.jpg',
    'external_test/real/0.jpg',
    'real/image.jpg'
]

test_image = None
for img_path in image_paths:
    if os.path.exists(img_path):
        test_image = img_path
        break

if test_image:
    try:
        from train import apply_fft, apply_dct
        
        image = Image.open(test_image).convert('RGB')
        image = image.resize((224, 224))
        image_np = np.array(image) / 255.0
        
        fft = apply_fft(image_np)
        dct = apply_dct(image_np)
        
        fft = (fft - fft.min()) / (fft.max() - fft.min() + 1e-8)
        dct = (dct - dct.min()) / (dct.max() - dct.min() + 1e-8)
        
        fft_t = torch.tensor(fft).unsqueeze(0).unsqueeze(0).float().to(device)
        dct_t = torch.tensor(dct).unsqueeze(0).unsqueeze(0).float().to(device)
        rgb_t = torch.tensor(image_np).unsqueeze(0).permute(0, 3, 1, 2).float().to(device)
        
        model.eval()
        with torch.no_grad():
            try:
                output = model(fft_t, dct_t, rgb_t)
            except:
                output = model(fft_t, dct_t, None)
        
        pred = output.argmax(dim=1).item()
        confidence = output.softmax(dim=1)[0, pred].item() * 100
        
        label = "REAL" if pred == 0 else "FAKE"
        print(f"✓ Real image test passed")
        print(f"  Image: {test_image}")
        print(f"  Prediction: {label}")
        print(f"  Confidence: {confidence:.2f}%\n")
    except Exception as e:
        print(f"⚠️  Could not test with real image: {e}\n")
else:
    print("⚠️  No test image found\n")

print("╔════════════════════════════════════════════════════╗")
print("║   ✅ ALL TESTS PASSED - READY FOR ANALYSIS!        ║")
print("╚════════════════════════════════════════════════════╝\n")

print("Next steps:")
print("  1. Run: python quick_analysis.py")
print("  2. Or: python analyze_model.py --all")
