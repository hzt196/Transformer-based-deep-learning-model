import torch
import torch.optim
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import os
from typing import Optional, Tuple, Dict, List, Union, TYPE_CHECKING
from torch.nn.utils.clip_grad import clip_grad_norm_

if TYPE_CHECKING:
    from torch.optim.optimizer import Optimizer

class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader, device, output_dir='outputs'):
        self.model = model.to(device)
        self.loaders = {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }
        self.device = device
        self.loss_history: Dict[str, List[float]] = {k: [] for k in ['train', 'val', 'test']}
        self.output_dir = output_dir

        # Ensure output directory exists
        import os
        os.makedirs(self.output_dir, exist_ok=True)

    def configure_optimizers(self, lr=0.00005, weight_decay=1e-4):
        # Use smaller initial learning rate and larger weight decay to prevent overfitting
        # Use AdamW optimizer
        optimizer = torch.optim.AdamW(  # type: ignore
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            eps=1e-8  # Improve numerical stability
        )

        # Use ReduceLROnPlateau for validation loss-based fine-tuning
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            'min',
            factor=0.5,
            patience=10,  # Increased patience to avoid premature learning rate reduction
            min_lr=5e-7   # Set minimum learning rate
        )

        return optimizer, scheduler

    def _run_epoch(self, loader, mode='train', optimizer: Optional['Optimizer'] = None, calculate_metrics=False) -> Union[float, Tuple[float, np.ndarray, np.ndarray]]:
        if mode == 'train':
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        total_new_feature_loss = 0.0
        # Add MAE and RMSE calculation
        total_mae = 0.0
        total_se = 0.0  # Sum of squared errors for RMSE calculation
        total_samples = 0

        criterion = torch.nn.MSELoss()

        all_targets = []
        all_outputs = []

        # Add progress bar
        progress_bar = tqdm(loader, desc=f"{mode.capitalize()}", leave=False)
        for inputs, targets in progress_bar:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            if mode == 'train' and optimizer is not None:
                optimizer.zero_grad()

            with torch.set_grad_enabled(mode == 'train'):
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)

                # Calculate loss for new feature separately
                new_feature_loss = criterion(outputs[:, -1], targets[:, -1])

                # Calculate MAE and SE
                batch_mae = torch.mean(torch.abs(outputs - targets)).item()
                batch_se = torch.sum((outputs - targets) ** 2).item()

                if mode == 'train' and optimizer is not None:
                    loss.backward()
                    clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            total_new_feature_loss += new_feature_loss.item() * inputs.size(0)
            total_mae += batch_mae * inputs.size(0)
            total_se += batch_se
            total_samples += inputs.size(0)

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mae': f'{batch_mae:.4f}',
                'new_feat_loss': f'{new_feature_loss.item():.4f}'
            })

            # Collect data for metric calculation
            if calculate_metrics:
                all_targets.append(targets.cpu().numpy())
                all_outputs.append(outputs.cpu().numpy())

        avg_loss = total_loss / total_samples
        avg_mae = total_mae / total_samples
        rmse = np.sqrt(total_se / total_samples)

        print(f"{mode} Avg Loss: {avg_loss:.4f}, MAE: {avg_mae:.4f}, RMSE: {rmse:.4f}")

        if calculate_metrics and len(all_targets) > 0:
            all_targets = np.concatenate(all_targets)
            all_outputs = np.concatenate(all_outputs)
            return avg_loss, all_targets, all_outputs

        return avg_loss

    def train(self, epochs=100, patience=10):
        optimizer, scheduler = self.configure_optimizers()

        best_loss = float('inf')
        no_improve = 0

        # Add total progress bar
        pbar = tqdm(range(epochs), desc="Training progress")
        for epoch in pbar:
            # Training phase
            train_loss = self._run_epoch(
                self.loaders['train'],
                'train',
                optimizer
            )
            assert isinstance(train_loss, float)
            self.loss_history['train'].append(train_loss)

            # Validation phase
            val_loss = self._run_epoch(self.loaders['val'], 'val')
            assert isinstance(val_loss, float)
            self.loss_history['val'].append(val_loss)

            # Update learning rate
            scheduler.step(val_loss)

            # Early stopping mechanism
            if val_loss < best_loss:
                best_loss = val_loss
                no_improve = 0
                model_path = os.path.join(self.output_dir, 'best_model.pth')
                torch.save(self.model.state_dict(), model_path)
                print(f"Epoch {epoch+1}: Validation loss improved to {val_loss:.4f}, saving model")
            else:
                no_improve += 1
                if no_improve >= patience:
                    pbar.write(f'Early stopping at epoch {epoch+1}')
                    break

            # Update progress bar info
            lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'train_loss': f'{train_loss:.4f}',
                'val_loss': f'{val_loss:.4f}',
                'lr': f'{lr:.2e}'
            })

        # Final test evaluation
        self.evaluate_test()
        # Evaluate on training set
        self.evaluate_train()

    def evaluate_train(self):
        """Evaluate on training set, calculate MAE and RMSE"""
        print("\nStarting model evaluation on training set...")
        with tqdm(total=2, desc="Training set evaluation progress") as pbar:
            pbar.set_description("Loading best model")
            model_path = os.path.join(self.output_dir, 'best_model.pth')
            state_dict = torch.load(model_path)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            pbar.update(1)

            pbar.set_description("Calculating training set metrics")
            # Run on training set
            total_mae = 0.0
            total_se = 0.0
            total_samples = 0
            new_feature_mae_sum = 0.0
            new_feature_se_sum = 0.0

            with torch.no_grad():
                for inputs, targets in tqdm(self.loaders['train'], desc="Processing training batches", leave=False):
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    outputs = self.model(inputs)

                    # Calculate overall metrics
                    batch_mae = torch.sum(torch.abs(outputs - targets)).item()
                    batch_se = torch.sum((outputs - targets) ** 2).item()

                    # Calculate new feature metrics
                    new_feature_mae = torch.sum(torch.abs(outputs[:, -1] - targets[:, -1])).item()
                    new_feature_se = torch.sum((outputs[:, -1] - targets[:, -1]) ** 2).item()

                    total_mae += batch_mae
                    total_se += batch_se
                    new_feature_mae_sum += new_feature_mae
                    new_feature_se_sum += new_feature_se
                    total_samples += inputs.size(0)

            # Calculate average metrics
            avg_mae = total_mae / total_samples
            rmse = np.sqrt(total_se / total_samples)
            new_feature_mae = new_feature_mae_sum / total_samples
            new_feature_rmse = np.sqrt(new_feature_se_sum / total_samples)

            # Output results
            print("="*50)
            print("Training Set Evaluation Results:")
            print(f"Overall MAE: {avg_mae:.4f}")
            print(f"Overall RMSE: {rmse:.4f}")
            print("-"*50)
            print("NewFeature Prediction Metrics:")
            print(f"NewFeature MAE: {new_feature_mae:.4f}")
            print(f"NewFeature RMSE: {new_feature_rmse:.4f}")
            print("="*50)

            pbar.update(1)

    def evaluate_test(self):
        """Final evaluation on test set using regression metrics"""
        print("\nStarting model evaluation on test set...")
        with tqdm(total=4, desc="Test evaluation progress") as pbar:
            pbar.set_description("Loading best model")
            model_path = os.path.join(self.output_dir, 'best_model.pth')
            state_dict = torch.load(model_path)
            self.model.load_state_dict(state_dict)
            pbar.update(1)

            pbar.set_description("Running on test set")
            result = self._run_epoch(self.loaders['test'], 'test', calculate_metrics=True)
            if isinstance(result, tuple):
                test_loss, targets, outputs = result
            else:
                test_loss = result
                targets = outputs = np.array([])
            self.loss_history['test'] = [test_loss]
            pbar.update(1)

            pbar.set_description("Calculating performance metrics")
            # Calculate MSE (already have it)
            mse = test_loss

            # Calculate RMSE
            rmse = np.sqrt(mse)

            # Calculate MAE
            mae = np.mean(np.abs(outputs - targets))

            # Calculate R²
            y_mean = np.mean(targets, axis=0)
            ss_tot = np.sum((targets - y_mean) ** 2)
            ss_res = np.sum((targets - outputs) ** 2)
            r2 = 1 - (ss_res / ss_tot)

            # Calculate relative error percentage, avoid division by zero
            mask = targets != 0
            if np.any(mask):
                mape = np.mean(np.abs((targets[mask] - outputs[mask]) / targets[mask])) * 100
            else:
                mape = np.nan

            pbar.update(1)

            # Calculate metrics for last column (NewFeature) separately
            new_feature_mae = np.mean(np.abs(outputs[:, -1] - targets[:, -1]))
            new_feature_rmse = np.sqrt(np.mean((outputs[:, -1] - targets[:, -1]) ** 2))

            # Format and output test set metrics
            print("="*50)
            print("Test Set Evaluation Results:")
            print(f"Overall MSE Loss: {mse:.4f}")
            print(f"Overall RMSE: {rmse:.4f}")
            print(f"Overall MAE: {mae:.4f}")
            print(f"Overall R²: {r2:.4f} (R² > 0.7 generally indicates good model fit)")
            if not np.isnan(mape):
                print(f"Overall MAPE: {mape:.2f}%")

            print("-"*50)
            print("NewFeature Prediction Metrics:")
            print(f"NewFeature MAE: {new_feature_mae:.4f}")
            print(f"NewFeature RMSE: {new_feature_rmse:.4f}")
            print("="*50)

            pbar.set_description("Evaluation complete")
            pbar.update(1)

        print(f'Test MSE Loss: {mse:.4f}')
        print(f'Test RMSE: {rmse:.4f}')
        print(f'Test MAE: {mae:.4f}')
        print(f'Test R²: {r2:.4f} - R² > 0.7 generally indicates good model fit')
        if not np.isnan(mape):
            print(f'Test MAPE: {mape:.2f}%')

        # Calculate prediction accuracy (custom metric)
        # Proportion of samples where relative error between predicted and actual values is within 10%
        rel_error = np.abs(outputs - targets) / (np.abs(targets) + 1e-10)  # Add small value to prevent division by zero
        accuracy_10pct = np.mean(rel_error < 0.1) * 100
        print(f'Proportion of predictions within 10% error: {accuracy_10pct:.2f}%')

    def plot_training_curve(self):
        """Plot training curve and save to file"""
        plt.figure(figsize=(12, 6))
        plt.plot(self.loss_history['train'], label='Training Loss')
        plt.plot(self.loss_history['val'], label='Validation Loss')
        if self.loss_history['test']:
            plt.axhline(y=self.loss_history['test'][0],
                        color='r',
                        linestyle='--',
                        label='Test Loss')
        plt.title('Training Progress')
        plt.xlabel('Epoch')
        plt.ylabel('MSE loss')
        plt.legend()
        plt.grid(True)
        save_path = os.path.join(self.output_dir, 'training_curve.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training curve saved as '{save_path}'")

    def _plot_prediction_scatter(self, targets, outputs):
        """Plot scatter plot of predicted vs actual values

        Generate two different types of scatter plots to evaluate model prediction performance:

        1. prediction_scatter.png (Feature breakdown plot):
           - Display each feature separately: show each output dimension as a separate subplot
           - Detailed analysis: can see where the model performs better or worse for specific features
           - R² value for each feature: intuitively understand the fit quality of each dimension
           - Suitable for diagnosis: can discover prediction issues for specific features

        2. all_features_scatter.png (Feature summary plot):
           - Comprehensive display of all features: place all dimensions' predictions vs actuals on one plot
           - Overall performance: provides global view of model overall prediction accuracy
           - More concise: only one plot, convenient for quick assessment of overall model performance
           - Higher data density: can visually see the distribution pattern of overall predictions

        When the model performs poorly on certain features, the feature breakdown plot clearly identifies
        problem areas, while the summary plot provides quick assessment of overall prediction effect.
        """
        print("\nGenerating scatter plot of predicted vs actual values...")

        # For better visualization, randomly sample some data points (max 1000)
        if len(targets) > 1000:
            indices = np.random.choice(len(targets), 1000, replace=False)
            sampled_targets = targets[indices]
            sampled_outputs = outputs[indices]
        else:
            sampled_targets = targets
            sampled_outputs = outputs

        # Calculate min and max values for all dimensions to determine plot range
        min_val = min(np.min(sampled_targets), np.min(sampled_outputs))
        max_val = max(np.max(sampled_targets), np.max(sampled_outputs))

        # Create separate scatter plots for each feature dimension
        feature_count = targets.shape[1]
        rows = int(np.ceil(feature_count / 3))  # Max 3 plots per row
        cols = min(feature_count, 3)

        plt.figure(figsize=(15, 5 * rows))

        # Feature name mapping for English titles
        english_feature_names = ['Timestamp', 'Airflow I0', 'Abdominal Pressure Belt Voltage I1', 'Chest Pressure Belt Voltage I2',
                                'Abdominal IMU X-Angle I3', 'Abdominal IMU Y-Angle I4', 'Abdominal IMU Z-Angular Acceleration I5',
                                'Abdominal IMU X-Position I6', 'Abdominal IMU Y-Position I7', 'Abdominal IMU Z-Position I8',
                                'Chest IMU X-Angle I9', 'Chest IMU Y-Angle I10', 'Chest IMU Z-Angle I11',
                                'Chest IMU X-Position I12', 'Chest IMU Y-Position I13', 'Chest IMU Z-Acceleration I14',
                                'Respiratory Pressure I15']

        # English feature names for other purposes
        feature_names = ['Timestamp', 'Airflow', 'Abdominal Pressure Belt Voltage', 'Chest Pressure Belt Voltage'] + [
            f'{"Abdominal" if 3 <= i <= 8 else "Chest"} IMU {["X-Angle", "Y-Angle", "Z-Angular Acceleration", "X-Position", "Y-Position", "Z-Position"][i % 6]}'
            for i in range(3, 15)
        ] + ['Extra Feature I15']

        for i in range(feature_count):
            plt.subplot(rows, cols, i + 1)

            # Plot scatter
            plt.scatter(sampled_targets[:, i], sampled_outputs[:, i],
                       alpha=0.5, label=english_feature_names[i] if i < len(english_feature_names) else f'Feature {i+1}')

            # Add y=x reference line
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='y=x')

            # Calculate R² value for this feature
            y_mean_i = np.mean(targets[:, i])
            ss_tot_i = np.sum((targets[:, i] - y_mean_i) ** 2)
            ss_res_i = np.sum((targets[:, i] - outputs[:, i]) ** 2)
            r2_i = 1 - (ss_res_i / ss_tot_i)

            # Remove subplot title, keep only axis labels
            plt.xlabel('True Values')
            plt.ylabel('Predicted Values')
            plt.legend()
            plt.grid(True)

        plt.tight_layout()
        scatter_path = os.path.join(self.output_dir, 'prediction_scatter.png')
        plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
        plt.close()

        # Plot summary scatter for all features (excluding timestamp)
        plt.figure(figsize=(10, 8))

        # Flatten all non-timestamp feature values into 1D array
        flat_targets = sampled_targets[:, 1:].flatten() if feature_count > 1 else sampled_targets.flatten()
        flat_outputs = sampled_outputs[:, 1:].flatten() if feature_count > 1 else sampled_outputs.flatten()

        plt.scatter(flat_targets, flat_outputs, alpha=0.5)
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='y=x')

        plt.title('All Physiological Features: Predicted vs True Values (Excluding Timestamp)')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        all_features_path = os.path.join(self.output_dir, 'all_features_scatter.png')
        plt.savefig(all_features_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Prediction scatter plots saved as '{scatter_path}' and '{all_features_path}'")
