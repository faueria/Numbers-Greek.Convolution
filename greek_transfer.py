"""
Greek Letters Transfer Learning
Author: Nihal Sandadi
Date: 11/23
Transfer learning from MNIST digits to Greek letters
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader

from main_mnist import MyNetwork

class GreekTransform:
    """
    Transform for Greek letters to match MNIST format:
    - Convert RGB to grayscale
    - Scale and affine transform
    - Center crop to 28x28
    - Invert colors (white on black)
    """
    def __init__(self):
        pass

    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36/128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x)

def create_greek_model(num_classes=3):
    """
    Create the transfer learning model:
    1. Load pre-trained MNIST network
    2. Freeze all weights
    3. Replace last layer for Greek letters
    """
    model = MyNetwork()
    model.load_state_dict(torch.load('mnist_model.pth'))

    for param in model.parameters():
        param.requires_grad = False
    
    model.fc2 = nn.Linear(50, num_classes)
    
    print("Created transfer learning model:")
    print(f"  - Loaded pre-trained MNIST weights")
    print(f"  - Frozen all layers")
    print(f"  - Replaced fc2 with: {model.fc2}")
    
    return model

def load_greek_data(data_path='greek_train', batch_size=5):
    """
    Load Greek letters dataset using ImageFolder
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        GreekTransform(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    dataset = torchvision.datasets.ImageFolder(
        root=data_path,
        transform=transform
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )
    
    print(f"Loaded Greek dataset:")
    print(f"  - Classes: {dataset.classes}")
    print(f"  - Number of samples: {len(dataset)}")
    print(f"  - Batch size: {batch_size}")
    
    return dataloader, dataset

def train_greek_model(model, train_loader, epochs=20):
    """
    Train only the last layer on Greek letters
    """
    optimizer = optim.SGD(model.fc2.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    
    losses = []
    accuracies = []
    
    print("\nStarting training on Greek letters...")
    print("Only training the last layer (fc2)")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = 100 * correct / total
        
        losses.append(epoch_loss)
        accuracies.append(epoch_accuracy)
        
        print(f'Epoch {epoch+1:2d}/{epochs}: Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.1f}%')
        
        if epoch_accuracy == 100.0:
            print(f"🎉 Perfect accuracy reached at epoch {epoch+1}!")
            break
    
    return losses, accuracies, epoch + 1

def plot_training_progress(losses, accuracies, actual_epochs):
    """
    Plot training loss and accuracy for Greek letters
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(range(1, actual_epochs + 1), losses, 'b-', marker='o', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss for Greek Letters')
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, actual_epochs + 1), accuracies, 'r-', marker='s', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training Accuracy for Greek Letters')
    ax2.set_ylim([0, 105])
    ax2.grid(True, alpha=0.3)
    
    ax2.axhline(y=100, color='green', linestyle='--', alpha=0.7, label='Perfect Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('greek_training_progress.png', dpi=150, bbox_inches='tight')
    print("Saved greek_training_progress.png")
    plt.show()

def test_greek_model(model, dataset):
    """
    Test the trained Greek model on the training data (since we have small dataset)
    """
    model.eval()
    correct = 0
    total = 0
    class_correct = [0, 0, 0]
    class_total = [0, 0, 0]
    
    print("\n" + "="*50)
    print("FINAL MODEL EVALUATION")
    print("="*50)
    
    with torch.no_grad():
        for i in range(len(dataset)):
            image, label = dataset[i]
            image = image.unsqueeze(0)
            
            output = model(image)
            _, predicted = torch.max(output.data, 1)
            
            total += 1
            correct += (predicted == label).sum().item()
            class_correct[label] += (predicted == label).sum().item()
            class_total[label] += 1
    
    accuracy = 100 * correct / total
    print(f"Overall Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    
    print("\nPer-class accuracy:")
    for i, class_name in enumerate(dataset.classes):
        class_acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"  {class_name}: {class_correct[i]}/{class_total[i]} ({class_acc:.1f}%)")
    
    return accuracy

def visualize_greek_samples(dataset):
    """
    Visualize some Greek letter samples after transformation
    """
    samples = []
    labels_found = []
    
    for i in range(len(dataset)):
        image, label = dataset[i]
        if label not in labels_found:
            samples.append((image, label, dataset.classes[label]))
            labels_found.append(label)
        if len(samples) == 3:  # We have 3 classes
            break
    
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    fig.suptitle('Greek Letter Samples (After Preprocessing)', fontsize=16)
    
    for idx, (image, label, class_name) in enumerate(samples):
        ax = axes[idx]
        img = image.squeeze().numpy()
        ax.imshow(img, cmap='gray')
        ax.set_title(f'Class: {class_name}\nLabel: {label}')
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig('greek_samples.png', dpi=150, bbox_inches='tight')
    print("Saved greek_samples.png")
    plt.show()

def main(argv):
    """
    Main function for Task 5: Transfer learning on Greek letters
    """
    print("="*50)
    print("Greek Letters Transfer Learning - Task 5")
    print("="*50)
    
    greek_data_path = 'greek_train'
    batch_size = 5
    max_epochs = 50
    
    try:
        print("\n1. Creating transfer learning model...")
        model = create_greek_model(num_classes=3)
        print("\n2. Loading Greek letters dataset...")
        train_loader, dataset = load_greek_data(greek_data_path, batch_size)
        print("\n3. Visualizing Greek letter samples...")
        visualize_greek_samples(dataset)
        print("\n4. Training on Greek letters...")
        losses, accuracies, actual_epochs = train_greek_model(model, train_loader, epochs=max_epochs)
        print("\n5. Plotting training progress...")
        plot_training_progress(losses, accuracies, actual_epochs)
        print("\n6. Final evaluation...")
        final_accuracy = test_greek_model(model, dataset)
        torch.save(model.state_dict(), 'greek_model.pth')
        print(f"\nSaved Greek model as greek_model.pth")
        
        perfect_epoch = None
        for epoch, acc in enumerate(accuracies, 1):
            if acc == 100.0:
                perfect_epoch = epoch
                break
        
        print("\n" + "="*60)
        print("TRANSFER LEARNING RESULTS")
        print("="*60)
        if perfect_epoch:
            print(f"Perfect accuracy achieved at epoch: {perfect_epoch}")
        else:
            print(f"Best accuracy: {max(accuracies):.1f}% (at epoch {accuracies.index(max(accuracies)) + 1})")
        print(f"Final accuracy: {final_accuracy:.1f}%")
        print("="*60)
        
        print("\n" + "="*50)
        print("Task 5 completed successfully!")
        print("Generated files:")
        print("  - greek_samples.png")
        print("  - greek_training_progress.png")
        print("  - greek_model.pth")
        print("="*50)
        
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Please make sure:")
        print("  1. You have run main_mnist.py to create mnist_model.pth")
        print("  2. The Greek dataset is in folder 'greek_train/'")
        print("  3. The folder structure is: greek_train/alpha/, greek_train/beta/, greek_train/gamma/")
        return 1
    except Exception as e:
        print(f"ERROR: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main(sys.argv)