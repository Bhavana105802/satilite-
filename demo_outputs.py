#!/usr/bin/env python3
"""
Interactive Demo Script - Show what the analysis outputs look like
This script creates sample visualizations to demonstrate the outputs
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import json
from datetime import datetime

def demo_explainability_output():
    """Generate sample explainability outputs"""
    
    print("\n" + "="*60)
    print("📊 SAMPLE EXPLAINABILITY OUTPUT")
    print("="*60)
    
    # Feature Importance Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    branches = ['FFT Branch', 'DCT Branch', 'RGB Branch']
    importance = [0.1234, 0.0956, 0.1567]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    bars = ax.bar(branches, importance, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Importance Score (KL Divergence)', fontsize=12)
    ax.set_title('Feature Branch Importance Analysis', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, importance):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('SAMPLE_feature_importance.png', dpi=150, bbox_inches='tight')
    print("✓ Sample feature_importance.png created")
    plt.close()
    
    # Prediction Explanation
    explanation = """
╔════════════════════════════════════════════════════╗
║          SAMPLE PREDICTION EXPLANATION             ║
╚════════════════════════════════════════════════════╝

Classification: FAKE
Confidence: 97.45%

KEY INSIGHTS:
─────────────
1. FFT Branch Analysis:
   - Detects frequency anomalies in the image
   - Highlights suspicious frequency patterns
   - High activation suggests synthetic artifacts
   - Activation intensity: 0.1234 (High)

2. DCT Branch Analysis:
   - Analyzes cosine-basis frequency components
   - Identifies compression artifacts
   - Useful for JPEG fake detection
   - Activation intensity: 0.0956 (Moderate)

3. RGB Branch Analysis:
   - Direct spatial feature extraction
   - Detects texture inconsistencies
   - Complements frequency analysis
   - Activation intensity: 0.1567 (Highest)

CONFIDENCE INTERPRETATION:
──────────────────────────
97.45% confidence indicates:
- Very confident prediction
- Strong agreement across all branches
- Reliable classification result
- Minimal uncertainty
    """
    
    print("\n" + explanation)
    print("✓ Sample explanation generated")


def demo_robustness_output():
    """Generate sample robustness testing outputs"""
    
    print("\n" + "="*60)
    print("🛡️  SAMPLE ROBUSTNESS TESTING OUTPUT")
    print("="*60)
    
    # Sample results
    results = {
        'Gaussian Noise': {
            0.05: {'accuracy': 94.5},
            0.1: {'accuracy': 91.2},
            0.15: {'accuracy': 87.8},
            0.2: {'accuracy': 83.4},
            0.3: {'accuracy': 76.2}
        },
        'Salt & Pepper': {
            0.02: {'accuracy': 95.1},
            0.05: {'accuracy': 92.7},
            0.1: {'accuracy': 88.3},
            0.15: {'accuracy': 84.1},
            0.2: {'accuracy': 79.5}
        },
        'Gaussian Blur': {
            0.1: {'accuracy': 96.2},
            0.2: {'accuracy': 93.8},
            0.3: {'accuracy': 89.4},
            0.4: {'accuracy': 85.1},
            0.5: {'accuracy': 80.7}
        },
        'Motion Blur': {
            0.1: {'accuracy': 94.8},
            0.2: {'accuracy': 91.5},
            0.3: {'accuracy': 87.2},
            0.4: {'accuracy': 82.3},
            0.5: {'accuracy': 77.9}
        },
        'Brightness': {
            -0.3: {'accuracy': 85.2},
            -0.15: {'accuracy': 91.4},
            0.0: {'accuracy': 97.6},
            0.15: {'accuracy': 92.1},
            0.3: {'accuracy': 87.3}
        },
        'Contrast': {
            -0.3: {'accuracy': 86.1},
            -0.15: {'accuracy': 92.3},
            0.0: {'accuracy': 97.6},
            0.15: {'accuracy': 91.8},
            0.3: {'accuracy': 88.5}
        },
        'JPEG Compression': {
            0.1: {'accuracy': 93.4},
            0.2: {'accuracy': 90.2},
            0.3: {'accuracy': 86.8},
            0.4: {'accuracy': 82.5},
            0.5: {'accuracy': 77.3}
        },
        'Affine Transforms': {
            0.1: {'accuracy': 92.7},
            0.2: {'accuracy': 89.3},
            0.3: {'accuracy': 85.6},
            0.4: {'accuracy': 81.2},
            0.5: {'accuracy': 76.8}
        }
    }
    
    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, (perturb_name, intensities_data) in enumerate(results.items()):
        intensities = sorted(intensities_data.keys())
        accuracies = [intensities_data[i]['accuracy'] for i in intensities]
        
        axes[idx].plot(intensities, accuracies, marker='o', linewidth=2.5, markersize=8, color='#FF6B6B')
        axes[idx].fill_between(intensities, accuracies, alpha=0.3, color='#FF6B6B')
        axes[idx].set_title(f'{perturb_name}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Accuracy (%)', fontsize=10)
        axes[idx].set_xlabel('Perturbation Intensity', fontsize=10)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].set_ylim([70, 100])
        
        for x, y in zip(intensities, accuracies):
            axes[idx].text(x, y+1, f'{y:.1f}%', ha='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('SAMPLE_robustness_results.png', dpi=150, bbox_inches='tight')
    print("✓ Sample robustness_results.png created")
    plt.close()
    
    # Comparison chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    perturb_names = list(results.keys())
    avg_accuracies = []
    
    for perturb_name in perturb_names:
        intensities_data = results[perturb_name]
        accs = [intensities_data[i]['accuracy'] for i in intensities_data.keys()]
        avg_accuracies.append(np.mean(accs))
    
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.7, len(perturb_names)))
    bars = ax.barh(perturb_names, avg_accuracies, color=colors, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Average Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Robustness Comparison: Average Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlim([70, 100])
    ax.grid(axis='x', alpha=0.3)
    
    for bar, val in zip(bars, avg_accuracies):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2., f'{val:.2f}%',
                ha='left', va='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('SAMPLE_robustness_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Sample robustness_comparison.png created")
    plt.close()
    
    # Summary table
    print("\n╔════════════════════════════════════════════════════╗")
    print("║        ROBUSTNESS EVALUATION SUMMARY               ║")
    print("╚════════════════════════════════════════════════════╝\n")
    
    for perturb_name, intensities_data in results.items():
        accs = [intensities_data[i]['accuracy'] for i in intensities_data.keys()]
        min_acc = np.min(accs)
        max_acc = np.max(accs)
        avg_acc = np.mean(accs)
        
        print(f"{perturb_name:20s} | Avg: {avg_acc:6.2f}% | Min: {min_acc:6.2f}% | Max: {max_acc:6.2f}%")
    
    all_accs = []
    for intensities_data in results.values():
        all_accs.extend([intensities_data[i]['accuracy'] for i in intensities_data.keys()])
    
    print(f"\n{'Overall':20s} | Avg: {np.mean(all_accs):6.2f}% | Min: {np.min(all_accs):6.2f}% | Max: {np.max(all_accs):6.2f}%")
    
    # Generate sample JSON report
    report = {
        'timestamp': datetime.now().isoformat(),
        'perturbation_results': results,
        'summary': {}
    }
    
    for perturb_name, intensities_data in results.items():
        accs = [intensities_data[i]['accuracy'] for i in intensities_data.keys()]
        report['summary'][perturb_name] = {
            'min_accuracy': float(np.min(accs)),
            'max_accuracy': float(np.max(accs)),
            'avg_accuracy': float(np.mean(accs)),
            'std_accuracy': float(np.std(accs)),
            'robustness_score': float(np.mean(accs))
        }
    
    with open('SAMPLE_robustness_report.json', 'w') as f:
        json.dump(report, f, indent=4)
    print("✓ Sample robustness_report.json created")


def show_usage_examples():
    """Show usage examples"""
    
    print("\n" + "="*60)
    print("🚀 QUICK START COMMANDS")
    print("="*60)
    
    commands = {
        "Full Analysis": "python analyze_model.py --all",
        "Explainability Only": "python analyze_model.py --explain",
        "Robustness Only": "python analyze_model.py --robustness",
        "Specific Image": "python analyze_model.py --explain --image test.jpg",
        "Quick Start": "python quick_analysis.py",
        "Custom Model": "python analyze_model.py --all --model checkpoint.pth",
        "Custom Data": "python analyze_model.py --all --data /path/to/data",
        "CPU Mode": "python analyze_model.py --all --device cpu"
    }
    
    for desc, cmd in commands.items():
        print(f"\n{desc}:")
        print(f"  $ {cmd}")


def show_file_outputs():
    """Show what files are generated"""
    
    print("\n" + "="*60)
    print("📁 OUTPUT FILES GENERATED")
    print("="*60)
    
    print("\n✅ Explainability Outputs:")
    print("  1. feature_importance.png")
    print("     └─ Bar chart showing FFT/DCT/RGB importance")
    print("  2. grad_cam_visualization.png")
    print("     └─ 4-panel Grad-CAM activation maps")
    print("  3. Console output")
    print("     └─ Detailed prediction explanation")
    
    print("\n✅ Robustness Outputs:")
    print("  1. robustness_results.png")
    print("     └─ 8 subplots (one per perturbation type)")
    print("  2. robustness_comparison.png")
    print("     └─ Bar chart comparing all perturbations")
    print("  3. robustness_report.json")
    print("     └─ Detailed numerical results")


def show_interpretation_guide():
    """Show how to interpret results"""
    
    print("\n" + "="*60)
    print("📖 HOW TO INTERPRET RESULTS")
    print("="*60)
    
    print("\n🔍 Explainability:")
    print("  • Red/hot colors in Grad-CAM = Important regions")
    print("  • Higher importance scores = More influential branch")
    print("  • Balanced scores across branches = Good model")
    
    print("\n🛡️ Robustness:")
    print("  • >90% avg accuracy = Excellent robustness")
    print("  • 80-90% avg accuracy = Good robustness")
    print("  • 70-80% avg accuracy = Fair robustness")
    print("  • <70% avg accuracy = Poor robustness")
    
    print("\n💡 Feature Importance Interpretation:")
    print("  • FFT importance = Frequency-domain artifact detection")
    print("  • DCT importance = Compression artifact detection")
    print("  • RGB importance = Spatial feature detection")


def main():
    """Run all demos"""
    
    print("\n" + "╔"+ "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + " "*15 + "📊 ANALYSIS OUTPUT DEMONSTRATION" + " "*12 + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    
    # Generate samples
    demo_explainability_output()
    demo_robustness_output()
    
    # Show guides
    show_usage_examples()
    show_file_outputs()
    show_interpretation_guide()
    
    print("\n" + "="*60)
    print("✅ DEMO COMPLETE")
    print("="*60)
    
    print("\n📝 Sample files created:")
    print("  • SAMPLE_feature_importance.png")
    print("  • SAMPLE_robustness_results.png")
    print("  • SAMPLE_robustness_comparison.png")
    print("  • SAMPLE_robustness_report.json")
    
    print("\n🚀 Next Steps:")
    print("  1. Review sample output files")
    print("  2. Read EXPLAINABILITY_ROBUSTNESS_GUIDE.md")
    print("  3. Run: python quick_analysis.py")
    print("  4. Check the generated results")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
