"""
Best Config Updater
Author: Nihal Sandadi
Date: 11/23
Utility to update the best configurations between experiment phases
Automatically finds the latest experiment ID
"""

import json
import pandas as pd
import os
import glob

def find_latest_experiment():
    """Find the most recent experiment ID automatically"""
    metrics_folders = glob.glob('results/metrics/*')
    if not metrics_folders:
        raise FileNotFoundError("No experiment results found. run experiments first.")
    
    latest_folder = max(metrics_folders, key=os.path.getctime)
    experiment_id = os.path.basename(latest_folder)
    
    print(f"Found latest experiment: {experiment_id}")
    return experiment_id

def update_best_configs():
    """Update the best configuration values for subsequent experiments"""
    
    try:
        experiment_id = find_latest_experiment()
        summary_file = f"results/metrics/{experiment_id}/experiment_summary.csv"
        df = pd.read_csv(summary_file)
        
        print(f"Analyzing results from: {experiment_id}")
        
        if any(df['Experiment'].str.startswith('Capacity_')):
            print("Updating based on Capacity experiments...")
            update_capacity_configs(df, experiment_id)
        elif any(df['Experiment'].str.startswith('Regularization_')):
            print("Updating based on Regularization experiments...")
            update_regularization_configs(df, experiment_id)
        elif any(df['Experiment'].str.startswith('Optimization_')):
            print("Updating based on Optimization experiments...")
            update_optimization_configs(df, experiment_id)
        else:
            print("Unknown experiment phase. Please check your experiment names.")
            
    except FileNotFoundError:
        print("Experiment summary file not found. Please run experiments first.")
    except Exception as e:
        print(f"Error updating configurations: {e}")

def update_capacity_configs(df, experiment_id):
    """Update regularization experiments with best capacity configuration"""
    capacity_experiments = df[df['Experiment'].str.startswith('Capacity_')]
    best_capacity = capacity_experiments.loc[capacity_experiments['Final_Test_Acc'].idxmax()]
    
    print(f"Best Capacity Configuration: {best_capacity['Experiment']}")
    print(f"Test Accuracy: {best_capacity['Final_Test_Acc']}%")
    print(f"conv1_filters: {best_capacity['conv1_filters']}")
    print(f"conv2_filters: {best_capacity['conv2_filters']}") 
    print(f"fc1_units: {best_capacity['fc1_units']}")
    
    with open('experiment_configs/regularization_experiments.py', 'r') as f:
        content = f.read()
    
    new_content = content.replace(
        "'conv1_filters': 20,",
        f"'conv1_filters': {int(best_capacity['conv1_filters'])},"
    ).replace(
        "'conv2_filters': 40,", 
        f"'conv2_filters': {int(best_capacity['conv2_filters'])},"
    ).replace(
        "'fc1_units': 100,",
        f"'fc1_units': {int(best_capacity['fc1_units'])},"
    )
    
    with open('experiment_configs/regularization_experiments.py', 'w') as f:
        f.write(new_content)
    
    print("Updated regularization experiments with best capacity!")

def update_regularization_configs(df, experiment_id):
    """Update optimization experiments with best regularization configuration"""
    reg_experiments = df[df['Experiment'].str.startswith('Regularization_')]
    best_reg = reg_experiments.loc[reg_experiments['Final_Test_Acc'].idxmax()]
    
    print(f"Best Regularization Configuration: {best_reg['Experiment']}")
    print(f"Test Accuracy: {best_reg['Final_Test_Acc']}%")
    print(f"dropout_rate: {best_reg['dropout_rate']}")
    
    with open('experiment_configs/regularization_experiments.py', 'r') as f:
        reg_content = f.read()
    
    import re
    conv1_match = re.search(r"'conv1_filters': (\d+)", reg_content)
    conv2_match = re.search(r"'conv2_filters': (\d+)", reg_content) 
    fc1_match = re.search(r"'fc1_units': (\d+)", reg_content)
    
    conv1_filters = int(conv1_match.group(1)) if conv1_match else 20
    conv2_filters = int(conv2_match.group(1)) if conv2_match else 40
    fc1_units = int(fc1_match.group(1)) if fc1_match else 100
    
    with open('experiment_configs/optimization_experiments.py', 'r') as f:
        content = f.read()
    
    new_content = content.replace(
        "'conv1_filters': 20,",
        f"'conv1_filters': {conv1_filters},"
    ).replace(
        "'conv2_filters': 40,",
        f"'conv2_filters': {conv2_filters},"
    ).replace(
        "'fc1_units': 100,",
        f"'fc1_units': {fc1_units},"
    ).replace(
        "'dropout_rate': 0.5,",
        f"'dropout_rate': {best_reg['dropout_rate']},"
    )
    
    if 'fc_dropout' in best_reg['Experiment'].lower():
        new_content = new_content.replace("'fc_dropout': False", "'fc_dropout': True")
    
    with open('experiment_configs/optimization_experiments.py', 'w') as f:
        f.write(new_content)
    
    print("Updated optimization experiments with best regularization!")

def update_optimization_configs(df, experiment_id):
    """Update architecture experiments with best optimization configuration"""
    opt_experiments = df[df['Experiment'].str.startswith('Optimization_')]
    best_opt = opt_experiments.loc[opt_experiments['Final_Test_Acc'].idxmax()]
    
    print(f"Best Optimization Configuration: {best_opt['Experiment']}")
    print(f"Test Accuracy: {best_opt['Final_Test_Acc']}%")
    print(f"batch_size: {best_opt['batch_size']}")
    print(f"learning_rate: {best_opt['learning_rate']}")
    
    with open('experiment_configs/optimization_experiments.py', 'r') as f:
        opt_content = f.read()
    
    import re
    conv1_match = re.search(r"'conv1_filters': (\d+)", opt_content)
    conv2_match = re.search(r"'conv2_filters': (\d+)", opt_content)
    fc1_match = re.search(r"'fc1_units': (\d+)", opt_content)
    dropout_match = re.search(r"'dropout_rate': ([\d.]+)", opt_content)
    
    conv1_filters = int(conv1_match.group(1)) if conv1_match else 20
    conv2_filters = int(conv2_match.group(1)) if conv2_match else 40
    fc1_units = int(fc1_match.group(1)) if fc1_match else 100
    dropout_rate = float(dropout_match.group(1)) if dropout_match else 0.5
    
    with open('experiment_configs/architecture_experiments.py', 'r') as f:
        content = f.read()
    
    new_content = content.replace(
        "'conv1_filters': 20,",
        f"'conv1_filters': {conv1_filters},"
    ).replace(
        "'conv2_filters': 40,",
        f"'conv2_filters': {conv2_filters},"
    ).replace(
        "'fc1_units': 100,",
        f"'fc1_units': {fc1_units},"
    ).replace(
        "'dropout_rate': 0.5,",
        f"'dropout_rate': {dropout_rate},"
    ).replace(
        "'batch_size': 64,",
        f"'batch_size': {int(best_opt['batch_size'])},"
    ).replace(
        "'learning_rate': 0.01,",
        f"'learning_rate': {best_opt['learning_rate']},"
    )
    
    with open('experiment_configs/architecture_experiments.py', 'w') as f:
        f.write(new_content)
    
    print("✅ Updated architecture experiments with best optimization!")

if __name__ == "__main__":
    update_best_configs()
    print("\n🎉 Configuration update complete! Ready for next phase.")