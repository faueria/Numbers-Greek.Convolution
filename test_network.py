"""
MNIST Network Testing
Author: Nihal Sandadi
Date: 11/23
Read the network and run it on the test set
"""

import sys
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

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

def load_test_data():
    """
    Load MNIST test data with same transforms as training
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

def test_first_ten_examples(model, test_set):
    """
    Test the model on first 10 examples from test set
    Prints detailed output and returns predictions
    """
    print("\n" + "="*60)
    print("TESTING FIRST 10 EXAMPLES")
    print("="*60)
    
    predictions = []
    
    for i in range(10):
        image, true_label = test_set[i]
        image_batch = image.unsqueeze(0)
        with torch.no_grad():
            output = model(image_batch)
        probabilities = torch.exp(output)
        _, predicted = torch.max(output, 1)
        predicted_label = predicted.item()

        predictions.append({
            'image': image,
            'true_label': true_label,
            'predicted_label': predicted_label,
            'probabilities': probabilities[0].numpy()
        })

        print(f"\n--- Example {i+1} ---")
        print(f"True label: {true_label}")
        print(f"Predicted:  {predicted_label}")
        print("Network outputs (probabilities):")
        
        for digit, prob in enumerate(probabilities[0]):
            print(f"  Digit {digit}: {prob:.2f}")
        
        if predicted_label == true_label:
            print("CORRECT")
        else:
            print("WRONG")
    
    return predictions

def plot_predictions(predictions):
    """
    Plot first 9 digits as 3x3 grid with predictions
    """
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    fig.suptitle('MNIST Predictions on First 9 Test Examples', fontsize=16, y=0.95)
    
    for i in range(9):
        row = i // 3
        col = i % 3
        ax = axes[row, col]
        
        data = predictions[i]
        image = data['image'].squeeze().numpy()
        true_label = data['true_label']
        predicted_label = data['predicted_label']
        
        ax.imshow(image, cmap='gray')
        
        color = 'green' if predicted_label == true_label else 'red'
        ax.set_title(f'True: {true_label} | Pred: {predicted_label}', color=color, fontweight='bold')
        
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig('test_predictions.png', dpi=150, bbox_inches='tight')
    print("\nSaved test_predictions.png")
    plt.show()

def main(argv):
    """
    Main function for Task 2: Test the trained network
    """
    print("="*50)
    print("MNIST Network Testing - Task 2")
    print("="*50)
    
    try:
        print("\n1. Loading trained model...")
        model = load_trained_model('mnist_model.pth')
        print("\n2. Loading test data...")
        test_set = load_test_data()
        print("\n3. Testing on first 10 examples...")
        predictions = test_first_ten_examples(model, test_set)
        
        correct = sum(1 for p in predictions if p['predicted_label'] == p['true_label'])
        accuracy = (correct / 10) * 100
        print(f"\n" + "="*40)
        print(f"OVERALL ACCURACY: {correct}/10 ({accuracy:.1f}%)")
        print("="*40)
        
        print("\n4. Generating prediction plot...")
        plot_predictions(predictions)
        
        print("\n" + "="*50)
        print("Task 2 completed successfully!")
        print("Generated files:")
        print("  - Console output with detailed probabilities")
        print("  - test_predictions.png")
        print("="*50)
        
    except FileNotFoundError:
        print("ERROR: Model file 'mnist_model.pth' not found!")
        print("run main_mnist.py first to train and save the model.")
        return 1
    except Exception as e:
        print(f"ERROR: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main(sys.argv)