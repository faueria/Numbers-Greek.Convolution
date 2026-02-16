"""
MNIST Digit Recognition Network
Author: Nihal Sandadi
Date: 11/23/25
Build and train a network to recognize digits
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

# Set random seeds for reproducibility
torch.manual_seed(42)

class MyNetwork(nn.Module):
    """
    CNN for MNIST digit recognition with architecture:
    - conv1: 10 filters of 5x5
    - maxpool1: 2x2 window + ReLU function applied
    - conv2: 20 filters of 5x5  
    - dropout: 0.5 rate
    - maxpool2: 2x2 window + ReLU function applied
    - flatten
    - fc1: 50 nodes + ReLU
    - fc2: 10 nodes + log_softmax
    """
    def __init__(self):
        super(MyNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.dropout = nn.Dropout2d(0.5)
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)
        
    # Forward pass sequence
    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = self.dropout(x)
        x = self.pool2(x)
        x = torch.relu(x)
        x = x.view(-1, 320)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        x = torch.log_softmax(x, dim=1)
        
        return x

def load_mnist_data(batch_size=64):
    """
    Load MNIST dataset with proper transforms
    Returns: train_loader, test_loader, test_set
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_set = torchvision.datasets.MNIST(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_set = torchvision.datasets.MNIST(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, test_set

def plot_first_six_images(test_set):
    """
    Plot first six images from MNIST test set
    """
    fig, axes = plt.subplots(2, 3, figsize=(8, 6))
    fig.suptitle('First Six MNIST Test Images', fontsize=16)
    
    for i in range(6):
        row = i // 3
        col = i % 3
        ax = axes[row, col]

        image, label = test_set[i]

        img = image.squeeze().numpy()
        ax.imshow(img, cmap='gray')
        ax.set_title(f'Label: {label}')
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig('first_six_images.png', dpi=150, bbox_inches='tight')
    print("Saved first_six_images.png")
    plt.show()

def evaluate_model(model, test_loader, criterion):
    """
    Evaluate model performance on test set
    Returns: test_loss, test_accuracy
    """
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            test_loss += criterion(output, target).item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    avg_loss = test_loss / len(test_loader)
    
    return avg_loss, accuracy

def train_network(model, train_loader, test_loader, epochs=5):
    """
    Train the neural network model and track performance
    Returns: train_losses, test_losses, train_accuracies, test_accuracies
    """
    criterion = nn.NLLLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []
    
    print("Starting training...")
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
        
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        
        test_loss, test_accuracy = evaluate_model(model, test_loader, criterion)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'  Test Loss:  {test_loss:.4f}, Test Acc:  {test_accuracy:.2f}%')
    
    return train_losses, test_losses, train_accuracies, test_accuracies

def plot_training_curves(train_losses, test_losses, train_accuracies, test_accuracies):
    """
    Plot training and testing loss/accuracy curves
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(train_losses, label='Training Loss', color='blue', marker='o')
    ax1.plot(test_losses, label='Test Loss', color='red', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(train_accuracies, label='Training Accuracy', color='blue', marker='o')
    ax2.plot(test_accuracies, label='Test Accuracy', color='red', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print("Saved training_curves.png")
    plt.show()

def save_model(model, filename='mnist_model.pth'):
    """Save trained model to file"""
    torch.save(model.state_dict(), filename)
    print(f"Model saved as {filename}")

def main(argv):
    """
    Main function to run MNIST digit recognition training
    Handles Task 1 requirements
    """
    print("=" * 50)
    print("MNIST Digit Recognition - Task 1")
    print("=" * 50)
    
    print("\n1. Loading MNIST dataset...")
    train_loader, test_loader, test_set = load_mnist_data(batch_size=64)
    
    print("\n2. Plotting first six test images...")
    plot_first_six_images(test_set)
    
    print("\n3. Initializing network...")
    model = MyNetwork()
    print("Network architecture:")
    print(model)
    
    # Train model
    print("\n4. Training network for 5 epochs...")
    train_losses, test_losses, train_accuracies, test_accuracies = train_network(
        model, train_loader, test_loader, epochs=5
    )
    
    print("\n5. Plotting training curves...")
    plot_training_curves(train_losses, test_losses, train_accuracies, test_accuracies)
    
    print("\n6. Saving trained model...")
    save_model(model, 'mnist_model.pth')
    
    print("\n" + "=" * 50)
    print("Completed successfully!")
    print("Generated files:")
    print("  - first_six_images.png")
    print("  - training_curves.png") 
    print("  - mnist_model.pth")
    print("=" * 50)

if __name__ == "__main__":
    main(sys.argv)