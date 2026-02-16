"""
Test Greek Model on Specific Images
Author: Nihal Sandadi
Date: 11/23
Testing the trained Greek model on specific alpha, beta, gamma images
"""

import sys
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from PIL import Image

from main_mnist import MyNetwork

class GreekTransform:
    """
    Same transform used during training
    """
    def __init__(self):
        pass

    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36/128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x)

def load_trained_greek_model(model_path='greek_model.pth'):
    """
    Load the trained Greek model
    """
    model = MyNetwork()
    model.fc2 = nn.Linear(50, 3)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    print(f"Loaded Greek model from {model_path}")
    return model

def load_and_test_specific_images(model, base_folder='greek_train'):
    """
    Load and test specific alpha, beta, gamma images
    """
    class_names = ['alpha', 'beta', 'gamma']
    class_to_idx = {'alpha': 0, 'beta': 1, 'gamma': 2}
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        GreekTransform(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_files = [
        'alpha_001.png', 'alpha_002.png', 'alpha_003.png',
        'beta_001.png', 'beta_002.png', 'beta_003.png', 
        'gamma_001.png', 'gamma_002.png', 'gamma_003.png'
    ]
    
    results = []
    
    print("\n" + "="*60)
    print("TESTING SPECIFIC GREEK IMAGES")
    print("="*60)
    
    for filename in test_files:
        true_class = filename.split('_')[0]
        true_label = class_to_idx[true_class]
        class_folder = os.path.join(base_folder, true_class)
        image_path = os.path.join(class_folder, filename)
        
        if not os.path.exists(image_path):
            print(f"File not found: {image_path}")
            continue
        
        try:
            image = Image.open(image_path).convert('RGB')
            transformed = transform(image)
            with torch.no_grad():
                output = model(transformed.unsqueeze(0))
                probabilities = torch.softmax(output, dim=1)
                _, predicted = torch.max(output, 1)
                predicted_label = predicted.item()
                confidence = probabilities[0][predicted_label].item()
            
            is_correct = (predicted_label == true_label)
            
            results.append({
                'filename': filename,
                'true_class': true_class,
                'true_label': true_label,
                'predicted_class': class_names[predicted_label],
                'predicted_label': predicted_label,
                'confidence': confidence,
                'is_correct': is_correct,
                'probabilities': probabilities[0].numpy(),
                'image': transformed.squeeze().numpy()
            })
            
            status = "CORRECT" if is_correct else "WRONG"
            print(f"{filename}: True={true_class}, Predicted={class_names[predicted_label]}, "
                  f"Confidence={confidence:.3f} {status}")
                  
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    
    return results, class_names

def plot_detailed_results(results, class_names):
    """
    Create detailed visualization of all test results
    """
    if not results:
        print("No results to plot")
        return
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle('Greek Model Predictions on Specific Test Images', fontsize=16, y=0.95)
    
    for i, result in enumerate(results):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        image = result['image']
        filename = result['filename']
        true_class = result['true_class']
        predicted_class = result['predicted_class']
        confidence = result['confidence']
        is_correct = result['is_correct']
        
        ax.imshow(image, cmap='gray')
        
        color = 'green' if is_correct else 'red'
        status = "✓" if is_correct else "✗"
        
        title = f'{filename}\nTrue: {true_class} | Pred: {predicted_class} {status}\nConf: {confidence:.3f}'
        ax.set_title(title, color=color, fontweight='bold', fontsize=9)
        
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig('specific_greek_predictions.png', dpi=150, bbox_inches='tight')
    print("\nSaved specific_greek_predictions.png")
    plt.show()

def print_detailed_analysis(results, class_names):
    """
    Print detailed analysis of the results
    """
    print("\n" + "="*60)
    print("DETAILED ANALYSIS")
    print("="*60)
    
    correct = sum(1 for r in results if r['is_correct'])
    total = len(results)
    accuracy = 100 * correct / total if total > 0 else 0
    
    print(f"Overall Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    
    print("\nPer-class accuracy:")
    for class_name in class_names:
        class_results = [r for r in results if r['true_class'] == class_name]
        if class_results:
            class_correct = sum(1 for r in class_results if r['is_correct'])
            class_total = len(class_results)
            class_accuracy = 100 * class_correct / class_total
            print(f"  {class_name}: {class_correct}/{class_total} ({class_accuracy:.1f}%)")
    
    print(f"\nConfidence Statistics:")
    print(f"  Average confidence: {sum(r['confidence'] for r in results) / len(results):.3f}")
    print(f"  Min confidence: {min(r['confidence'] for r in results):.3f}")
    print(f"  Max confidence: {max(r['confidence'] for r in results):.3f}")
    
    misclassified = [r for r in results if not r['is_correct']]
    if misclassified:
        print(f"\nMisclassified images ({len(misclassified)}):")
        for r in misclassified:
            print(f"  {r['filename']}: True={r['true_class']}, Predicted={r['predicted_class']}, "
                  f"Confidence={r['confidence']:.3f}")
            
            print("    Probabilities: ", end="")
            for j, prob in enumerate(r['probabilities']):
                print(f"{class_names[j]}: {prob:.3f}  ", end="")
            print()
    
    high_confidence = [r for r in results if r['is_correct'] and r['confidence'] > 0.9]
    if high_confidence:
        print(f"\nHigh-confidence correct predictions ({len(high_confidence)} with confidence > 0.9):")
        for r in high_confidence:
            print(f"  {r['filename']}: Confidence={r['confidence']:.3f}")

def main(argv):
    """
    Main function to test specific Greek images
    """
    print("="*50)
    print("Testing Specific Greek Images - Task 5 Extension")
    print("="*50)
    
    base_folder = 'greek_train'
    
    try:
        print("\n1. Loading trained Greek model...")
        model = load_trained_greek_model('greek_model.pth')
        print("\n2. Testing specific alpha, beta, gamma images...")
        results, class_names = load_and_test_specific_images(model, base_folder)
        if not results:
            print("No results to analyze!")
            return 1
        print("\n3. Generating detailed analysis...")
        print_detailed_analysis(results, class_names)
        print("\n4. Creating visualization...")
        plot_detailed_results(results, class_names)
        print("\n" + "="*50)
        print("Testing completed successfully!")
        print("Generated files:")
        print("  - Console output with detailed analysis")
        print("  - specific_greek_predictions.png")
        print("="*50)
        
    except FileNotFoundError:
        print("ERROR: Greek model file 'greek_model.pth' not found")
        print("Please run greek_transfer.py first to train and save the Greek model.")
        return 1
    except Exception as e:
        print(f"ERROR: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main(sys.argv)