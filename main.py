import torch
import numpy as np
from dataprocess import RespirationDataProcessor
from model import FullBodyRespirationTransformer
from train import ModelTrainer
from torch.utils.data import DataLoader

def main():
    # Configuration parameters
    config = {
        'data_path': r'received_data_2min_2_filter_with_marks_with_timepoints_filtered.csv',  # File that can be accessed
        'seq_length': 200,
        'split_ratios': (0.7, 0.15, 0.15),  # Training, validation, test
        'batch_size': 32,  # Reduced batch size for better generalization
        'd_model': 384,    # Further increased model capacity
        'nhead': 8,        # Number of attention heads
        'num_layers': 6,   # Maintain deep network depth
        'epochs': 300      # Significantly increased training epochs
    }

    # Specify feature columns to use (remove unnecessary features)
    # Keep timestamp, I0 (airflow), I1 (abdominal pressure band voltage), I2 (chest pressure band voltage) and NewFeature
    features_to_use = ['I0', 'I1', 'I2','I13','NewFeature']
    config['input_dim'] = len(features_to_use)  # Set input dimension based on actual number of features used

    print(f"Configuration: {config}")
    print(f"Features to use: {features_to_use}")
    #  'batch_size': 64,
    #  'd_model': 128,
    #  'num_layers': 4,
    #  'epochs': 200
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data preparation
    processor = RespirationDataProcessor(config['data_path'], config['seq_length'], features_to_use)
    train_set, val_set, test_set = processor.create_datasets(config['split_ratios'])
    print(f"OK - Dataset preparation complete. Training set: {len(train_set)}, Validation set: {len(val_set)}, Test set: {len(test_set)}")
    # Create data loaders
    def create_loader(dataset):
        return DataLoader(
            dataset,
            batch_size=config['batch_size'],
            shuffle=(dataset == train_set),  # Only shuffle training set
            pin_memory=True,
            num_workers=4,
            persistent_workers=False
        )

    train_loader = create_loader(train_set)
    val_loader = create_loader(val_set)
    test_loader = create_loader(test_set)
    print("Data loaders created.")
    # Model initialization
    print("Initializing model...")
    model = FullBodyRespirationTransformer(
        input_dim=config['input_dim'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        seq_length=config['seq_length']
    )
    print(f"Model initialized. Parameters: {sum(p.numel() for p in model.parameters())}")
    # Set output directory
    output_dir = '/home/hzt/model0708/outputs'
    print(f"Output files will be saved to: {output_dir}")

    # Training and evaluation
    trainer = ModelTrainer(model, train_loader, val_loader, test_loader, device, output_dir=output_dir)
    trainer.train(epochs=config['epochs'])
    trainer.plot_training_curve()

    # Collect prediction results on test set for plotting scatter
    print("Collecting test set predictions for scatter plot...")
    model.eval()
    all_targets = []
    all_outputs = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs).cpu().numpy()
            all_targets.append(targets.numpy())
            all_outputs.append(outputs)

    # Concatenate batch results
    if all_targets and all_outputs:
        all_targets = np.concatenate(all_targets)
        all_outputs = np.concatenate(all_outputs)
        # Plot prediction scatter
        trainer._plot_prediction_scatter(all_targets, all_outputs)
    else:
        print("Warning: No predictions collected, cannot plot scatter")

    # Save complete results
    import os
    results_path = os.path.join(output_dir, 'training_results.pth')
    torch.save({
        'model_state': model.state_dict(),
        'train_loss': trainer.loss_history['train'],
        'val_loss': trainer.loss_history['val'],
        'test_loss': trainer.loss_history['test']
    }, results_path)
    print(f"Complete training results saved to: {results_path}")
    print("Program execution complete.")

if __name__ == "__main__":
    main()
