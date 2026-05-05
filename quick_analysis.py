"""
Quick-Start Analysis Script - One-Command Complete Model Analysis
Just run: python quick_analysis.py
"""

import os
import sys
import torch
from pathlib import Path

def check_files():
    """Check if required files exist"""
    required_files = ['train.py', 'best_model.pth', 'explainability.py', 'robustness_test.py']
    
    print("📋 Checking required files...")
    missing = []
    for f in required_files:
        if not os.path.exists(f):
            missing.append(f)
            print(f"  ❌ {f}")
        else:
            print(f"  ✓ {f}")
    
    if missing:
        print(f"\n⚠️  Missing files: {', '.join(missing)}")
        print("Please ensure all files are in the same directory")
        return False
    
    print("\n✓ All files present!\n")
    return True


def check_directories():
    """Check if test data directories exist"""
    print("📁 Checking data directories...")
    
    dirs = {
        'external_test/real': 'External test - Real images',
        'external_test/fake': 'External test - Fake images',
        'real': 'Training - Real images',
        'fake': 'Training - Fake images'
    }
    
    found = {}
    for dir_path, desc in dirs.items():
        if os.path.exists(dir_path):
            count = sum(1 for f in Path(dir_path).rglob('*') if f.is_file() and f.suffix.lower() in ['.jpg', '.png', '.jpeg'])
            print(f"  ✓ {dir_path:20s} ({count} images) - {desc}")
            found[dir_path] = count
        else:
            print(f"  ⚠ {dir_path:20s} (not found)")
    
    print()
    return found


def main():
    print("╔════════════════════════════════════════════════════╗")
    print("║   🚀 QUICK-START MODEL ANALYSIS                   ║")
    print("║   Explainability + Robustness Testing             ║")
    print("╚════════════════════════════════════════════════════╝\n")
    
    # Check files
    if not check_files():
        sys.exit(1)
    
    # Check directories
    dirs_found = check_directories()
    
    if not dirs_found or all(v == 0 for v in dirs_found.values()):
        print("⚠️  No images found in expected directories")
        print("Please ensure your test data is properly structured")
        return
    
    # Check GPU
    print("🖥️  GPU Status...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Using: {device}")
    if device.type == 'cuda':
        print(f"  GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    else:
        print("  ⚠️  GPU not available, using CPU (slower)\n")
    
    # Run analysis
    print("🔄 Starting analysis pipeline...\n")
    
    try:
        from analyze_model import main as run_analysis
        
        # Simulate command line arguments
        sys.argv = ['quick_analysis.py', '--all', '--device', device.type]
        run_analysis()
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "="*60)
    print("✅ Analysis Complete!")
    print("="*60)
    print("\n📊 Generated Files:")
    print("  - feature_importance.png")
    print("  - grad_cam_visualization.png")
    print("  - robustness_results.png")
    print("  - robustness_comparison.png")
    print("  - robustness_report.json")
    print("\n📖 For detailed analysis, check the console output above")


if __name__ == "__main__":
    main()
