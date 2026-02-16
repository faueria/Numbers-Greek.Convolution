"""
MNIST Custom Digits Testing
Author: Nihal Sandadi
Date: 11/23
Test the network on new handwritten inputs
"""

import sys
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os
from PIL import Image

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

def preprocess_custom_image(image_path):
    """
    Preprocess custom handwritten digit image to match MNIST format
    Steps: 
    1. Read image
    2. Convert to grayscale
    3. Resize to 28x28
    4. Invert colors (black on white → white on black)
    5. Normalize like MNIST data
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    inverted = 255 - resized
    tensor = torch.from_numpy(inverted).float()
    tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0)
    tensor = (tensor - 0.1307) / 0.3081
    plot_image = inverted
    
    return tensor, plot_image

def test_custom_digits(model, folder_path='0-9 numbers'):
    """
    Test the model on handwritten digits
    """
    print("\n" + "="*60)
    print("TESTING HANDWRITTEN DIGITS")
    print("="*60)
    
    results = []
    digit_files = [f"{i}.png" for i in range(10)]
    
    for digit_file in digit_files:
        image_path = os.path.join(folder_path, digit_file)
        
        if not os.path.exists(image_path):
            print(f"{image_path} not found, skipping...")
            continue
        
        try:
            true_label = int(digit_file.split('.')[0])
            input_tensor, plot_image = preprocess_custom_image(image_path)

            with torch.no_grad():
                output = model(input_tensor)

            probabilities = torch.exp(output)
            _, predicted = torch.max(output, 1)
            predicted_label = predicted.item()
            confidence = probabilities[0][predicted_label].item()
            
            results.append({
                'true_label': true_label,
                'predicted_label': predicted_label,
                'confidence': confidence,
                'probabilities': probabilities[0].numpy(),
                'image': plot_image,
                'filename': digit_file
            })
            
            print(f"\n--- Testing {digit_file} ---")
            print(f"True digit: {true_label}")
            print(f"Predicted:  {predicted_label} (confidence: {confidence:.2f})")
            
            if predicted_label == true_label:
                print("CORRECT")
            else:
                print("WRONG")
                print("All probabilities:")
                for i, prob in enumerate(probabilities[0]):
                    print(f"  {i}: {prob:.3f}")
                    
        except Exception as e:
            print(f"Error processing {digit_file}: {e}")
    
    return results

def plot_custom_results(results):
    """
    Plot custom handwritten digits with predictions
    """
    if not results:
        print("No results to plot")
        return
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    fig.suptitle('Network Predictions on Handwritten Digits', fontsize=16, y=0.95)
    
    for i, result in enumerate(results):
        row = i // 5
        col = i % 5
        ax = axes[row, col]
        
        image = result['image']
        true_label = result['true_label']
        predicted_label = result['predicted_label']
        confidence = result['confidence']
        
        ax.imshow(image, cmap='gray')
        
        color = 'green' if predicted_label == true_label else 'red'
        status = "y" if predicted_label == true_label else "n"
        
        ax.set_title(f'True: {true_label} | Pred: {predicted_label} {status}\nConf: {confidence:.2f}', 
                    color=color, fontweight='bold', fontsize=10)
        
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig('custom_digits_predictions.png', dpi=150, bbox_inches='tight')
    print("\nSaved custom_digits_predictions.png")
    plt.show()

def check_image_preview(folder_path='0-9 numbers'):
    """
    Show before/after preprocessing to verify the inversion
    """
    print("\nPreprocessing preview (first image):")
    
    test_file = "0.png"
    test_path = os.path.join(folder_path, test_file)
    
    if os.path.exists(test_path):
        original = cv2.imread(test_path)
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        _, processed = preprocess_custom_image(test_path)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        ax1.imshow(original_gray, cmap='gray')
        ax1.set_title('Original (Black on White)')
        ax1.set_xticks([])
        ax1.set_yticks([])
        
        ax2.imshow(processed, cmap='gray')
        ax2.set_title('Processed (White on Black)')
        ax2.set_xticks([])
        ax2.set_yticks([])
        
        plt.tight_layout()
        plt.savefig('preprocessing_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()

def main(argv):
    """
    Main function for Task 3: Test on custom handwritten digits
    """
    print("="*50)
    print("MNIST Custom Digits Testing - Task 3")
    print("="*50)

    custom_folder = '0-9 numbers'
    
    try:
        print("\n1. Loading trained model...")
        model = load_trained_model('mnist_model.pth')
        print("\n2. Checking image preprocessing...")
        check_image_preview(custom_folder)
        print("\n3. Testing on custom handwritten digits...")
        results = test_custom_digits(model, custom_folder)
        
        if results:
            correct = sum(1 for r in results if r['predicted_label'] == r['true_label'])
            accuracy = (correct / len(results)) * 100
            print(f"\n" + "="*40)
            print(f"OVERALL ACCURACY ON CUSTOM DIGITS: {correct}/{len(results)} ({accuracy:.1f}%)")
            print("="*40)
            print("\n4. Generating results plot...")
            plot_custom_results(results)
        else:
            print("No results to display!")
        
        print("\n" + "="*50)
        print("Completed successfully!")
        print("Generated files:")
        print("  - Console output with predictions")
        print("  - preprocessing_comparison.png")
        print("  - custom_digits_predictions.png")
        print("="*50)
        
    except FileNotFoundError:
        print("ERROR: Model file 'mnist_model.pth' not found!")
        print("Please run main_mnist.py first to train and save the model.")
        return 1
    except Exception as e:
        print(f"ERROR: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main(sys.argv)