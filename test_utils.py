"""
Quick testing and debugging utilities
- Test model on sample images
- Dataset statistics
- Model validation
"""

import torch
import torch.nn as nn
from pathlib import Path
import os
import argparse
from train import DualBranchFakeDetector, SatelliteImageDataset, load_dataset
import numpy as np
from PIL import Image
from collections import Counter
import warnings

warnings.filterwarnings('ignore')


def get_dataset_stats(dataset_path):
    """Print dataset statistics"""
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    
    real_dir = os.path.join(dataset_path, 'real')
    fake_dir = os.path.join(dataset_path, 'fake')
    
    real_images = []
    fake_images = []
    
    if os.path.exists(real_dir):
        real_images = [f for f in os.listdir(real_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    if os.path.exists(fake_dir):
        fake_images = [f for f in os.listdir(fake_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    print(f"\n📁 Directory: {dataset_path}")
    print(f"  Real images: {len(real_images)}")
    print(f"  Fake images: {len(fake_images)}")
    print(f"  Total images: {len(real_images) + len(fake_images)}")
    
    if len(real_images) > 0:
        print(f"\n📊 Real image info:")
        sizes = []
        for img_name in real_images[:5]:  # Check first 5
            img_path = os.path.join(real_dir, img_name)
            try:
                img = Image.open(img_path)
                sizes.append(img.size)
                print(f"  - {img_name}: {img.size} {img.format}")
            except:
                pass
        if sizes:
            avg_size = tuple(int(np.mean([s[i] for s in sizes])) for i in range(2))
            print(f"  Average size: {avg_size}")
    
    if len(fake_images) > 0:
        print(f"\n📊 Fake image info:")
        sizes = []
        for img_name in fake_images[:5]:  # Check first 5
            img_path = os.path.join(fake_dir, img_name)
            try:
                img = Image.open(img_path)
                sizes.append(img.size)
                print(f"  - {img_name}: {img.size} {img.format}")
            except:
                pass
        if sizes:
            avg_size = tuple(int(np.mean([s[i] for s in sizes])) for i in range(2))
            print(f"  Average size: {avg_size}")
    
    print("\n✓ Dataset ready!" if (len(real_images) > 0 and len(fake_images) > 0) 
          else "\n✗ Dataset incomplete!")
    print("=" * 60 + "\n")


def test_model_architecture():
    """Test model creation and forward pass"""
    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE TEST")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Create model
    model = DualBranchFakeDetector().to(device)
    model.eval()
    print("✓ Model created successfully")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Test forward pass
    print(f"\nTesting forward pass...")
    batch_size = 2
    
    fft_input = torch.randn(batch_size, 1, 224, 224).to(device)
    dct_input = torch.randn(batch_size, 1, 224, 224).to(device)
    rgb_input = torch.randn(batch_size, 3, 224, 224).to(device)
    
    with torch.no_grad():
        output = model(fft_input, dct_input, rgb_input)
    
    print(f"  Input shapes: FFT{fft_input.shape}, DCT{dct_input.shape}, RGB{rgb_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output values: {output[0]}")
    
    # Test softmax
    probabilities = torch.softmax(output, dim=1)
    print(f"  Softmax: {probabilities[0]}")
    print(f"  Predicted class: {torch.argmax(output[0]).item()}")
    
    print("\n✓ Model test passed!")
    print("=" * 60 + "\n")


def test_data_loading(dataset_path, batch_size=16):
    """Test data loading pipeline"""
    print("\n" + "=" * 60)
    print("DATA LOADING TEST")
    print("=" * 60)
    
    try:
        train_loader, val_loader = load_dataset(dataset_path, 224, batch_size, 0.8)
        
        print(f"\n✓ Data loaders created successfully")
        print(f"\nTrain batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        
        # Get first batch
        print(f"\nFetching first batch...")
        batch = next(iter(train_loader))
        
        print(f"\nFirst batch contents:")
        print(f"  FFT shape: {batch['fft'].shape}")
        print(f"  DCT shape: {batch['dct'].shape}")
        print(f"  RGB shape: {batch['rgb'].shape}")
        print(f"  Labels shape: {batch['label'].shape}")
        print(f"  Labels: {batch['label'].tolist()}")
        
        print(f"\n✓ Data loading test passed!")
        
    except Exception as e:
        print(f"\n✗ Data loading failed: {str(e)}")
    
    print("=" * 60 + "\n")


def test_model_save_load():
    """Test model saving and loading"""
    print("\n" + "=" * 60)
    print("MODEL SAVE/LOAD TEST")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create and save model
    print("\nCreating model...")
    model1 = DualBranchFakeDetector().to(device)
    model1.eval()
    
    save_path = 'test_model.pth'
    
    print(f"Saving model to {save_path}...")
    torch.save(model1.state_dict(), save_path)
    
    # Load model
    print("Loading model...")
    model2 = DualBranchFakeDetector().to(device)
    model2.load_state_dict(torch.load(save_path, map_location=device))
    model2.eval()
    
    # Compare outputs
    print("Comparing model outputs...")
    
    fft_input = torch.randn(1, 1, 224, 224).to(device)
    dct_input = torch.randn(1, 1, 224, 224).to(device)
    rgb_input = torch.randn(1, 3, 224, 224).to(device)
    
    with torch.no_grad():
        out1 = model1(fft_input, dct_input, rgb_input)
        out2 = model2(fft_input, dct_input, rgb_input)
    
    max_diff = (out1 - out2).abs().max().item()
    print(f"  Max output difference: {max_diff:.2e}")
    
    if max_diff < 1e-5:
        print("✓ Save/load test passed!")
    else:
        print("✗ Save/load test failed!")
    
    # Cleanup
    os.remove(save_path)
    
    print("=" * 60 + "\n")


def quick_check(dataset_path):
    """Run all checks"""
    print("\n" + "🔍 QUICK SYSTEM CHECK 🔍".center(60, "="))
    
    # Check PyTorch
    print(f"\n1️⃣  PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Check dataset
    print(f"\n2️⃣  Checking dataset...")
    get_dataset_stats(dataset_path)
    
    # Test model
    print(f"3️⃣  Testing model architecture...")
    test_model_architecture()
    
    # Test data loading
    print(f"4️⃣  Testing data loading...")
    test_data_loading(dataset_path)
    
    # Test save/load
    print(f"5️⃣  Testing model save/load...")
    test_model_save_load()
    
    print("✅ All checks completed!".center(60, "=") + "\n")


def main():
    parser = argparse.ArgumentParser(description='Quick testing and debugging utilities')
    parser.add_argument('--dataset', type=str, default=r'c:\Users\jeshn\OneDrive\Desktop\dataset',
                       help='Path to dataset')
    parser.add_argument('--stats', action='store_true', help='Show dataset statistics')
    parser.add_argument('--model-test', action='store_true', help='Test model architecture')
    parser.add_argument('--data-test', action='store_true', help='Test data loading')
    parser.add_argument('--save-load-test', action='store_true', help='Test model save/load')
    parser.add_argument('--all', action='store_true', help='Run all tests')
    
    args = parser.parse_args()
    
    if args.all or not any([args.stats, args.model_test, args.data_test, args.save_load_test]):
        quick_check(args.dataset)
    else:
        if args.stats:
            get_dataset_stats(args.dataset)
        if args.model_test:
            test_model_architecture()
        if args.data_test:
            test_data_loading(args.dataset)
        if args.save_load_test:
            test_model_save_load()


if __name__ == '__main__':
    main()
