"""
MNIST Network Analysis
Author: Nihal Sandadi
Date: 11/23
Examine and analyze the network's first layer filters
"""

import sys
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import cv2
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from main_mnist import MyNetwork

def load_trained_model(model_path='mnist_model.pth'):
    """
    Load the trained model from file
    """
    model = MyNetwork()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print(f"Loaded trained model from {model_path}")
    return model

def print_model_structure(model):
    """
    Print the complete model structure and layer names
    """
    print("\n" + "="*60)
    print("NETWORK STRUCTURE")
    print("="*60)
    print(model)
    
    print("\n" + "="*60)
    print("LAYER NAMES AND SHAPES")
    print("="*60)
    for name, param in model.named_parameters():
        print(f"{name:20} | Shape: {param.shape} | Requires Grad: {param.requires_grad}")

def analyze_first_layer_weights(model):
    """
    Extract and analyze weights from the first convolutional layer
    """
    print("\n" + "="*60)
    print("FIRST LAYER (conv1) WEIGHT ANALYSIS")
    print("="*60)
    
    conv1_weights = model.conv1.weight.data
    print(f"conv1 weights shape: {conv1_weights.shape}")
    
    print("\nDetailed filter weights:")
    for i in range(conv1_weights.shape[0]):
        print(f"\n--- Filter {i} ---")
        filter_weights = conv1_weights[i, 0].numpy()
        for row in range(5):
            row_vals = [f"{filter_weights[row, col]:7.3f}" for col in range(5)]
            print("  " + " ".join(row_vals))
    
    return conv1_weights

def visualize_filters(conv1_weights):
    """
    Visualize the 10 filters from the first convolutional layer
    Creates a 3x4 grid (with 2 empty spots for 10 filters)
    """
    print("\n" + "="*60)
    print("VISUALIZING CONV1 FILTERS")
    print("="*60)
    
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.suptitle('First Convolutional Layer Filters (conv1)', fontsize=16, y=0.95)
    
    for i in range(10):
        row = i // 4
        col = i % 4
        ax = axes[row, col]
        
        filter_weights = conv1_weights[i, 0].numpy()
        
        vmin = filter_weights.min()
        vmax = filter_weights.max()
        
        im = ax.imshow(filter_weights, cmap='coolwarm', vmin=vmin, vmax=vmax)
        ax.set_title(f'Filter {i}', fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    for i in range(10, 12):
        row = i // 4
        col = i % 4
        axes[row, col].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('conv1_filters.png', dpi=150, bbox_inches='tight')
    print("Saved conv1_filters.png")
    plt.show()

def visualize_filter_effects(model, test_set):
    """
    Apply each filter to the first training example using OpenCV's filter2D
    and visualize the results side-by-side with the filters
    """
    print("\n" + "="*60)
    print("VISUALIZING FILTER EFFECTS USING OpenCV filter2D")
    print("="*60)
    
    first_image, first_label = test_set[0]
    image_np = first_image.squeeze().numpy()
    
    print(f"First training example - Label: {first_label}")
    print(f"Image shape: {image_np.shape}")
    print(f"Image intensity range: [{image_np.min():.3f}, {image_np.max():.3f}]")
    
    with torch.no_grad():
        conv1_weights = model.conv1.weight.data
    fig, axes = plt.subplots(4, 5, figsize=(16, 12))
    fig.suptitle('conv1 Filters and Their Effects on First Training Example', fontsize=16, y=0.95)
    
    ax = axes[0, 0]
    ax.imshow(image_np, cmap='gray')
    ax.set_title('Original Image\nLabel: {}'.format(first_label), fontweight='bold', fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    
    for i in range(1, 5):
        axes[0, i].set_visible(False)
    
    for i in range(10):
        row = (i // 5) + 1
        col = i % 5
        
        filter_weights = conv1_weights[i, 0].numpy()
        
        filtered_image = cv2.filter2D(image_np, -1, filter_weights)
        
        ax_filter = axes[row*2 - 2, col]
        vmin_filter = filter_weights.min()
        vmax_filter = filter_weights.max()
        im_filter = ax_filter.imshow(filter_weights, cmap='coolwarm', 
                                   vmin=vmin_filter, vmax=vmax_filter)
        ax_filter.set_title(f'Filter {i}\nWeights', fontweight='bold', fontsize=9)
        ax_filter.set_xticks([])
        ax_filter.set_yticks([])
        plt.colorbar(im_filter, ax=ax_filter, fraction=0.046, pad=0.04)
        
        ax_output = axes[row*2 - 1, col]
        output_normalized = (filtered_image - filtered_image.min()) / (filtered_image.max() - filtered_image.min() + 1e-8)
        im_output = ax_output.imshow(output_normalized, cmap='gray')
        ax_output.set_title(f'Filter {i} Output\nActivation Map', fontweight='bold', fontsize=9)
        ax_output.set_xticks([])
        ax_output.set_yticks([])
        plt.colorbar(im_output, ax=ax_output, fraction=0.046, pad=0.04)
        
        print(f"\nFilter {i}:")
        print(f"  Weight range: [{filter_weights.min():.3f}, {filter_weights.max():.3f}]")
        print(f"  Output range: [{filtered_image.min():.3f}, {filtered_image.max():.3f}]")
    
    plt.tight_layout()
    plt.savefig('conv1_filter_results.png', dpi=150, bbox_inches='tight')
    print("\nSaved conv1_filter_results.png")
    plt.show()
    
    return image_np

def analyze_filter_patterns(conv1_weights):
    """
    Analyze what patterns each filter might be detecting
    """
    print("\n" + "="*60)
    print("FILTER PATTERN ANALYSIS")
    print("="*60)
    
    for i in range(conv1_weights.shape[0]):
        filter_weights = conv1_weights[i, 0].numpy()
        
        mean_val = np.mean(filter_weights)
        std_val = np.std(filter_weights)
        max_val = np.max(filter_weights)
        min_val = np.min(filter_weights)
        
        print(f"\nFilter {i}:")
        print(f"  Mean: {mean_val:7.3f}, Std: {std_val:7.3f}")
        print(f"  Range: [{min_val:7.3f}, {max_val:7.3f}]")


def load_test_data():
    """
    Load MNIST test data for filter effect visualization
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_set = torchvision.datasets.MNIST(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    return test_set

def analyze_filter_correlations(conv1_weights, test_set):
    """
    Analyze which filters activate strongly on which digits
    """
    print("\n" + "="*60)
    print("FILTER-DIGIT CORRELATION ANALYSIS")
    print("="*60)
    
    digit_examples = []
    digit_labels = []
    
    for digit in range(10):
        for i in range(len(test_set)):
            img, label = test_set[i]
            if label == digit:
                digit_examples.append(img.squeeze().numpy())
                digit_labels.append(label)
                break
    
    activation_strengths = np.zeros((10, 10))
    
    with torch.no_grad():
        conv1_weights_np = conv1_weights.numpy()
    
    for digit_idx, (digit_img, true_label) in enumerate(zip(digit_examples, digit_labels)):
        print(f"\nDigit {true_label}:")
        for filter_idx in range(10):
            filter_weights = conv1_weights_np[filter_idx, 0]
            filtered = cv2.filter2D(digit_img, -1, filter_weights)
            activation = np.abs(filtered).mean()
            activation_strengths[filter_idx, digit_idx] = activation
            print(f"  Filter {filter_idx}: {activation:.3f}")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(activation_strengths, cmap='YlOrRd')
    ax.set_xlabel('Digit Class')
    ax.set_ylabel('Filter Index')
    ax.set_title('Filter Activation Strength by Digit Class', fontweight='bold')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_yticklabels([str(i) for i in range(10)])
    
    for i in range(10):
        for j in range(10):
            text = ax.text(j, i, f'{activation_strengths[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    plt.colorbar(im, ax=ax, label='Mean Absolute Activation')
    plt.tight_layout()
    plt.savefig('filter_digit_correlations.png', dpi=150, bbox_inches='tight')
    print("\nSaved filter_digit_correlations.png")
    plt.show()

def main(argv):
    """
    Main function for Task 4: Analyze network layers and filters
    """
    print("="*50)
    print("MNIST Network Analysis - Task 4")
    print("="*50)
    
    try:
        print("\n1. Loading trained model...")
        model = load_trained_model('mnist_model.pth')        
        print("\n2. Analyzing model structure...")
        print_model_structure(model)        
        print("\n3. Analyzing first convolutional layer weights...")
        conv1_weights = analyze_first_layer_weights(model)        
        print("\n4. Visualizing filters...")
        visualize_filters(conv1_weights)        
        print("\n5. Analyzing filter patterns...")
        analyze_filter_patterns(conv1_weights)        
        print("\n6. Loading test data for filter effect visualization...")
        test_set = load_test_data()        
        print("\n7. Visualizing filter effects...")
        visualize_filter_effects(model, test_set)
        print("\n8. Analyzing filter-digit correlations...")
        analyze_filter_correlations(conv1_weights, test_set)
        
        print("\n" + "="*50)
        print("Task 4 completed successfully!")
        print("Generated files:")
        print("  - Console output with detailed weight analysis")
        print("  - conv1_filters.png (3x4 grid of filter visualizations)")
        print("  - conv1_filter_effects.png (filter applications)")
        print("="*50)
        
    except FileNotFoundError:
        print("❌ ERROR: Model file 'mnist_model.pth' not found!")
        print("Please run main_mnist.py first to train and save the model.")
        return 1
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main(sys.argv)