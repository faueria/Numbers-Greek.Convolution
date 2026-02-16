"""
MNIST/FashionMNIST Experiment Runner
Author: Nihal Sandadi
Date: 11/23/25
Automated experimentation with network architectures
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import json
import csv
import os
from datetime import datetime
from torch.utils.data import DataLoader

from experiment_configs.capacity_experiments import CAPACITY_EXPERIMENTS
from experiment_configs.regularization_experiments import REGULARIZATION_EXPERIMENTS  
from experiment_configs.optimization_experiments import OPTIMIZATION_EXPERIMENTS
from experiment_configs.architecture_experiments import ARCHITECTURE_EXPERIMENTS


class ConfigurableNetwork(nn.Module):
    """
    Flexible CNN that can be configured for different experiments
    """
    def __init__(self, config):
        super(ConfigurableNetwork, self).__init__()
        self.config = config
    
        self.conv1 = nn.Conv2d(1, config['conv1_filters'], kernel_size=config.get('conv1_kernel', 5))
        self.pool1 = nn.MaxPool2d(config.get('pool1_size', 2))
        self.conv2 = nn.Conv2d(config['conv1_filters'], config['conv2_filters'], kernel_size=config.get('conv2_kernel', 5))
        self.dropout1 = nn.Dropout2d(config.get('dropout_rate', 0.5))
        self.pool2 = nn.MaxPool2d(config.get('pool2_size', 2))
        self.flattened_size = self._calculate_flattened_size(config)
        self.fc1 = nn.Linear(self.flattened_size, config['fc1_units'])
        self.dropout2 = None
        if config.get('fc_dropout', False):
            self.dropout2 = nn.Dropout(config.get('fc_dropout_rate', 0.5))
        self.fc2 = nn.Linear(config['fc1_units'], 10)
        self.activation = self.get_activation(config.get('activation', 'relu'))
    
    def _calculate_flattened_size(self, config):
        """
        Dynamically calculate the flattened size after conv layers
        based on kernel sizes and pooling
        """
        h, w = 28, 28
    
        k1 = config.get('conv1_kernel', 5)
        h = h - k1 + 1
        w = w - k1 + 1
    
        p1 = config.get('pool1_size', 2)
        h = h // p1
        w = w // p1
    
        k2 = config.get('conv2_kernel', 5)
        h = h - k2 + 1
        w = w - k2 + 1
    
        p2 = config.get('pool2_size', 2)
        h = h // p2
        w = w // p2
    
        flattened_size = config['conv2_filters'] * h * w
        print(f"Calculated flattened size: {flattened_size} (from {h}x{w} with {config['conv2_filters']} filters)")
        return flattened_size
        
    def get_activation(self, activation_name):
        """Get activation function by name"""
        activations = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'elu': nn.ELU(),
            'tanh': nn.Tanh()
        }
        return activations.get(activation_name, nn.ReLU())
        
    def forward(self, x):
        x = self.pool1(self.activation(self.conv1(x)))
        x = self.pool2(self.activation(self.conv2(x)))
        x = self.dropout1(x)
    
        x = x.view(-1, self.flattened_size)
        x = self.activation(self.fc1(x))
    
        if self.dropout2 is not None:
            x = self.dropout2(x)
        
        x = self.fc2(x)
        return torch.log_softmax(x, dim=1)

class ExperimentRunner:
    """
    Main class to run and track experiments
    """
    def __init__(self, dataset='fashion_mnist'):
        self.dataset = dataset
        self.results = []
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        os.makedirs(f'results/metrics/{self.experiment_id}', exist_ok=True)
        os.makedirs(f'results/models/{self.experiment_id}', exist_ok=True)
        
    def load_data(self, batch_size=64):
        """Load MNIST or FashionMNIST dataset"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        if self.dataset == 'fashion_mnist':
            train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
            test_set = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
        else:
            train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
            test_set = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
            
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader
    
    def train_model(self, model, train_loader, test_loader, config):
        """Train a single model and return metrics"""
        criterion = nn.NLLLoss()
    
        optimizer_name = config.get('optimizer', 'sgd')
        if optimizer_name == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 0))
        elif optimizer_name == 'rmsprop':
            optimizer = optim.RMSprop(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 0))
        elif optimizer_name == 'adagrad':
            optimizer = optim.Adagrad(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 0))
        else:
            optimizer = optim.SGD(model.parameters(), 
                                  lr=config['learning_rate'], 
                                  momentum=config.get('momentum', 0.9),
                                  weight_decay=config.get('weight_decay', 0))

        
        train_losses = []
        test_losses = []
        train_accuracies = []
        test_accuracies = []
        epoch_times = []
        
        print(f"  Training for {config['epochs']} epochs...")
        
        for epoch in range(config['epochs']):
            start_time = time.time()
            
            # Training phase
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
            
            test_loss, test_accuracy = self.evaluate_model(model, test_loader, criterion)
            
            epoch_time = time.time() - start_time
            
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            train_accuracies.append(train_accuracy)
            test_accuracies.append(test_accuracy)
            epoch_times.append(epoch_time)
            
            if (epoch + 1) % 5 == 0:
                print(f"    Epoch {epoch+1}: Train Acc: {train_accuracy:.2f}%, "
                      f"Test Acc: {test_accuracy:.2f}%, Time: {epoch_time:.2f}s")
        
        final_metrics = {
            'final_train_accuracy': train_accuracies[-1],
            'final_test_accuracy': test_accuracies[-1],
            'best_test_accuracy': max(test_accuracies),
            'avg_epoch_time': np.mean(epoch_times),
            'total_training_time': np.sum(epoch_times),
            'overfitting_gap': train_accuracies[-1] - test_accuracies[-1],
            'convergence_epoch': self.find_convergence_epoch(test_accuracies),
            'parameter_count': sum(p.numel() for p in model.parameters()),
            'train_losses': train_losses,
            'test_losses': test_losses,
            'train_accuracies': train_accuracies,
            'test_accuracies': test_accuracies
        }
        
        return final_metrics
    
    def find_convergence_epoch(self, accuracies, threshold=0.1):
        """Find when model converges (accuracy changes less than threshold)"""
        if len(accuracies) < 2:
            return 0
        
        for i in range(1, len(accuracies)):
            if abs(accuracies[i] - accuracies[i-1]) < threshold:
                return i
        return len(accuracies) - 1
    
    def evaluate_model(self, model, test_loader, criterion):
        """Evaluate model on test set"""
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
    
    def run_experiment(self, config, experiment_name):
        """Run a single experiment with given configuration"""
        print(f"\nRunning experiment: {experiment_name}")
        print(f"Configuration: {config}")
        
        train_loader, test_loader = self.load_data(config['batch_size'])
        
        model = ConfigurableNetwork(config)
        metrics = self.train_model(model, train_loader, test_loader, config)
        
        result = {
            'experiment_name': experiment_name,
            'config': config,
            'metrics': metrics
        }
        
        self.results.append(result)
        
        self.save_experiment_result(result, experiment_name)
        
        print(f"  Completed! Final Test Accuracy: {metrics['final_test_accuracy']:.2f}%")
        
        return result
    
    def save_experiment_result(self, result, experiment_name):
        """Save experiment results to files"""
        metrics_file = f'results/metrics/{self.experiment_id}/{experiment_name}.csv'
        with open(metrics_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            for key, value in result['metrics'].items():
                if key not in ['train_losses', 'test_losses', 'train_accuracies', 'test_accuracies']:
                    writer.writerow([key, value])
        
        config_file = f'results/metrics/{self.experiment_id}/{experiment_name}_config.json'
        with open(config_file, 'w') as f:
            json.dump(result['config'], f, indent=2)
        
        self.plot_training_curves(result, experiment_name)
    
    def plot_training_curves(self, result, experiment_name):
        """Plot and save training curves"""
        metrics = result['metrics']
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        ax1.plot(metrics['train_losses'], label='Training Loss')
        ax1.plot(metrics['test_losses'], label='Test Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Test Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(metrics['train_accuracies'], label='Training Accuracy')
        ax2.plot(metrics['test_accuracies'], label='Test Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Test Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        table_data = [
            ['Final Train Acc', f"{metrics['final_train_accuracy']:.2f}%"],
            ['Final Test Acc', f"{metrics['final_test_accuracy']:.2f}%"],
            ['Best Test Acc', f"{metrics['best_test_accuracy']:.2f}%"],
            ['Overfitting Gap', f"{metrics['overfitting_gap']:.2f}%"],
            ['Avg Epoch Time', f"{metrics['avg_epoch_time']:.2f}s"],
            ['Total Time', f"{metrics['total_training_time']:.2f}s"],
            ['Parameters', f"{metrics['parameter_count']:,}"],
            ['Convergence Epoch', metrics['convergence_epoch']]
        ]
        
        ax3.axis('off')
        table = ax3.table(cellText=table_data, loc='center', cellLoc='left')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax3.set_title('Experiment Summary')
        
        config = result['config']
        config_summary = [
            ['conv1_filters', config['conv1_filters']],
            ['conv2_filters', config['conv2_filters']],
            ['fc1_units', config['fc1_units']],
            ['dropout_rate', config.get('dropout_rate', 0.5)],
            ['batch_size', config['batch_size']],
            ['learning_rate', config['learning_rate']],
            ['epochs', config['epochs']]
        ]
        
        ax4.axis('off')
        config_table = ax4.table(cellText=config_summary, loc='center', cellLoc='left')
        config_table.auto_set_font_size(False)
        config_table.set_fontsize(10)
        config_table.scale(1.2, 1.5)
        ax4.set_title('Configuration')
        
        plt.suptitle(f'{experiment_name}\n{self.dataset.replace("_", " ").title()}', fontsize=16, y=0.95)
        plt.tight_layout()
        plt.savefig(f'results/metrics/{self.experiment_id}/{experiment_name}_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def run_experiment_batch(self, experiments, phase_name):
        """Run a batch of experiments"""
        print(f"\n{'='*60}")
        print(f"PHASE: {phase_name}")
        print(f"{'='*60}")
        
        for exp_name, config in experiments.items():
            self.run_experiment(config, f"{phase_name}_{exp_name}")
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        if not self.results:
            print("No results to summarize!")
            return
        
        summary_file = f'results/metrics/{self.experiment_id}/experiment_summary.csv'
        with open(summary_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            headers = ['Experiment', 'Final_Test_Acc', 'Best_Test_Acc', 'Overfitting_Gap',
                      'Total_Time_s', 'Avg_Epoch_Time_s', 'Parameters', 'Convergence_Epoch',
                      'conv1_filters', 'conv2_filters', 'fc1_units', 'dropout_rate',
                      'batch_size', 'learning_rate']
            writer.writerow(headers)
            
            for result in self.results:
                config = result['config']
                metrics = result['metrics']
                
                row = [
                    result['experiment_name'],
                    f"{metrics['final_test_accuracy']:.2f}",
                    f"{metrics['best_test_accuracy']:.2f}",
                    f"{metrics['overfitting_gap']:.2f}",
                    f"{metrics['total_training_time']:.2f}",
                    f"{metrics['avg_epoch_time']:.2f}",
                    metrics['parameter_count'],
                    metrics['convergence_epoch'],
                    config['conv1_filters'],
                    config['conv2_filters'],
                    config['fc1_units'],
                    config.get('dropout_rate', 0.5),
                    config['batch_size'],
                    config['learning_rate']
                ]
                writer.writerow(row)
        
        print(f"\nSummary report saved to: {summary_file}")
        
        best_result = max(self.results, key=lambda x: x['metrics']['final_test_accuracy'])
        print(f"\n{'='*60}")
        print("BEST CONFIGURATION SUMMARY")
        print(f"{'='*60}")
        print(f"Experiment: {best_result['experiment_name']}")
        print(f"Final Test Accuracy: {best_result['metrics']['final_test_accuracy']:.2f}%")
        print(f"Best Test Accuracy: {best_result['metrics']['best_test_accuracy']:.2f}%")
        print(f"Total Training Time: {best_result['metrics']['total_training_time']:.2f}s")
        print(f"Parameters: {best_result['metrics']['parameter_count']:,}")
        print(f"\nConfiguration: {best_result['config']}")

def main():
    """Main function to run all experiments"""
    print("MNIST/FashionMNIST Architecture Experiments")
    print("="*50)
    
    dataset_choice = input("Choose dataset (1 for MNIST, 2 for FashionMNIST): ").strip()
    dataset = 'fashion_mnist' if dataset_choice == '2' else 'mnist'
    
    runner = ExperimentRunner(dataset=dataset)
    
    runner.run_experiment_batch(CAPACITY_EXPERIMENTS, "Capacity")
    runner.run_experiment_batch(REGULARIZATION_EXPERIMENTS, "Regularization") 
    runner.run_experiment_batch(OPTIMIZATION_EXPERIMENTS, "Optimization")
    runner.run_experiment_batch(ARCHITECTURE_EXPERIMENTS, "Architecture")
    
    runner.generate_summary_report()
    
    print(f"\nAll experiments completed! Results saved in results/metrics/{runner.experiment_id}/")

if __name__ == "__main__":
    main()