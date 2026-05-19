# Multimodal Respiration Signal Prediction with Transformer

This repository contains the implementation of a Transformer-based deep learning model for respiratory signal prediction using multimodal physiological data. The model predicts key respiratory nodes (inspiration/expiration phases) from synchronized sensor data including airflow, IMU motion, and surface tension measurements.

## Project Context

This code is part of an undergraduate project titled **"Multimodal Respiratory Signal Acquisition and Prediction of Key Respiratory Nodes Based on STM32F407"** at Beijing University of Posts and Telecommunications (BUPT) in collaboration with Queen Mary University of London (QMUL).

The system integrates:

- **STM32F407 microcontroller** for synchronized multimodal data acquisition (1 kHz)
- **Multiple sensor modalities**: airflow meter, IMU (MPU9250), body surface tension bands, and diaphragm EMG (gold standard)
- **Transformer-based deep learning model** for predicting respiratory node timing with ~400 ms lead time

> **Note**: This research focuses on **offline analysis** based on retrospectively collected clinical data, not real-time patient monitoring. All experiments were conducted on datasets from Peking University Third Hospital's Respiratory ICU.

## Repository Structure

```
model0717/
├── dataprocess.py          # Data processing pipeline
├── model.py                # Transformer model architecture
├── train.py                # Training and evaluation pipeline
├── main.py                 # Model training entry point
├── test.py                 # Testing and visualization scripts
├── requirements.txt        # Python dependencies
├── pyrightconfig.json      # Type checking configuration
├── received_data_2min_2_filter_with_marks_with_timepoints_filtered.csv  
└── README.md              # This file
```

## Model Architecture

The `FullBodyRespirationTransformer` model consists of:

- **Input Embedding**: Linear projection from feature space (C=5) to d_model=384
- **Positional Encoding**: Sinusoidal positional encoding for temporal information
- **Transformer Encoder**: 6 layers, 8 attention heads, GELU activation
- **Global Attention Layer**: Multi-head attention for sequence-wide context
- **Dual-Head Output**:
  - Shared output layer for all features
  - Specialized prediction head for NewFeature (EMG-derived countdown)

**Key Features**:

- Layer normalization and residual connections
- Dropout regularization (0.1-0.2) to prevent overfitting
- Adaptive average pooling for sequence aggregation
- Gradient clipping (max norm = 1.0)

## Data Processing (`dataprocess.py`)

The `RespirationDataProcessor` class handles:

- **Data Loading**: Supports multiple CSV formats with automatic column detection
- **Feature Selection**: Configurable feature subset (default: I0, I1, I2, I13, NewFeature)
- **Preprocessing**:
  - Timestamp parsing and normalization
  - MinMax scaling (0-1) per feature channel
  - Sequence generation with sliding windows (T=200, 1 kHz → 200 ms)
- **Dataset Splitting**: Sequential split (70% train, 15% validation, 15% test) preserving temporal order

### Feature Descriptions

| Feature    | Description                        | Physiological Source     |
| ---------- | ---------------------------------- | ------------------------ |
| I0         | Airflow rate (V)                   | Respiratory flow meter   |
| I1         | Abdominal band voltage (V)         | Body Surface Band Sensor |
| I2         | Chest pressure band voltage (V)    | Chest tension sensor     |
| I8         | Abdominal IMU Z-axis acceleration  | MPU9250 (abdomen)        |
| I12        | Chest IMU Z-axis acceleration      | MPU9250 (chest)          |
| I13        | Chest IMU Y-Position               | MPU9250 (chest)          |
| NewFeature | Time-to-next-respiratory-node (ms) | EMG-derived label        |

## Installation

```bash
# Clone the repository (if part of larger project)
cd model0717

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- `torch >= 2.0.0` (PyTorch with GPU support recommended)
- `numpy >= 1.21.0`
- `pandas >= 1.3.0`
- `matplotlib >= 3.5.0` (for visualization)
- `scikit-learn >= 1.0.0`
- `tqdm >= 4.62.0`

## Quick Start

### 1. Training the Model

```bash
python main.py
```

**Training Configuration** (modify in `main.py`):

```python
config = {
    'data_path': 'received_data_2min_2_filter_with_marks_with_timepoints_filtered.csv',
    'seq_length': 200,
    'split_ratios': (0.7, 0.15, 0.15),
    'batch_size': 32,
    'd_model': 384,
    'nhead': 8,
    'num_layers': 6,
    'epochs': 300
}
```

**Features**: By default uses `['I0', 'I1', 'I2', 'I13', 'NewFeature']`. Modify in `main.py`:

```python
features_to_use = ['I0', 'I1', 'I2', 'I13', 'NewFeature']
```

**Outputs**: Training artifacts saved to `/home/hzt/model0708/outputs/` (modify `output_dir` in `main.py`):

- `best_model.pth` - Best model checkpoint
- `training_curve.png` - Loss curves
- `training_results.pth` - Complete training metrics

### 2. Testing and Evaluation

```bash
python test.py
```

**Evaluation includes**:

- Batch inference on sampled test segment
- Inverse normalization to original units
- CSV export: `prediction_comparison_<timestamp>.csv`
- Metrics: MAE, RMSE, R², MAPE
- Scatter plots: `prediction_scatter.png`, `all_features_scatter.png`

**Visualization Configuration** (in `test.py`):

```python
config = {
    'sample_ratio': 0.7,      # Proportion of test set to visualize
    'segment_length': 10000    # Number of samples to plot
}
```

### 3. Custom Dataset

To use your own data:

1. **Format**: CSV file with columns: `timestamp`, `I0`-`I15`, `NewFeature`
2. **Place**: Update `data_path` in config
3. **Features**: Modify `features_to_use` list
4. **Preprocessing**: The pipeline automatically handles:
   - MinMax scaling per channel
   - Sequence windowing (T=200)
   - Train/val/test split

## Model Training Details (`train.py`)

The `ModelTrainer` class implements:

- **Optimizer**: AdamW (`lr=5e-5`, `weight_decay=1e-4`, `eps=1e-8`)
- **Learning Rate Scheduler**: ReduceLROnPlateau (factor=0.5, patience=10, min_lr=5e-7)
- **Loss Function**: Mean Squared Error (MSE)
- **Early Stopping**: Patience=10 epochs on validation loss
- **Gradient Clipping**: Max norm = 1.0
- **Metrics Tracked**: MSE, MAE, RMSE, R², MAPE

### Key Training Parameters

```python
# Optimizer configuration
optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=1e-4)

# Scheduler
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=5e-7)

# Early stopping
patience = 10 epochs  # Stop if no validation improvement
```

## Evaluation Metrics

| Metric         | Formula                             | Unit                       | Description                       |
| -------------- | ----------------------------------- | -------------------------- | --------------------------------- |
| **MAE**  | `mean(                              | y_pred - y_true            | )`                                |
| **RMSE** | `sqrt(mean((y_pred - y_true)²))` | ms                         | Penalizes large errors            |
| **R²**  | `1 - SS_res / SS_tot`             | -                          | Variance explained (good if >0.7) |
| **MAPE** | `mean(                              | (y_pred - y_true) / y_true | ) × 100%`                        |
| **WAPE** | `sum(                               | y_pred - y_true            | ) / sum(                          |

**Expected Performance** (from paper results):

- Training MAE: ~28.1 ms
- Test MAE (overall): **29.4 ms**
- Local MAE (per-window): ~3.33 ms
- Maximum MAE (worst case): 64 ms
- R²: >0.7 (good fit)

## Results Interpretation

### Temporal Lead Time

The model achieves **~400 ms prediction lead time** ahead of external physiological signals (airflow, IMU, tension). This means the model can predict the onset of inspiration/expiration approximately 400 milliseconds before it manifests in measurable signals like airflow or chest/abdomen motion.

### Feature Importance

Based on Pearson correlation analysis (see `figures/feature_influence_correlation.png`):

1. **I0 (Airflow)**: Strongest predictor
2. **IMU channels (I8, I12)**: High correlation with respiratory motion
3. **Tension bands (I1)**: Moderate correlation
4. **Other IMU axes**: Lower but still informative

The final model uses 4 channels: **I0, I1, I8, I12 + NewFeature** (5 total).

### Ablation Study Results

| Configuration                        | Test MAE (ms)  | Improvement      |
| ------------------------------------ | -------------- | ---------------- |
| Airflow only (I0)                    | 68.4           | -                |
| Airflow + Tension (I0, I1)           | 51.3           | -25.0%           |
| Airflow + Tension + IMU (I0, I1, I2) | 42.1           | -17.9%           |
| **Optimal (I1, I8, I0, I12)**  | **29.4** | **-30.2%** |

Adding I2 or I15 to optimal set increases MAE → these features introduce noise.

## Configuration Files

### `pyrightconfig.json`

Type checking configuration for VS Code/Pyright:

- Python version: **3.10**
- Type checking mode: **basic** (disabled for faster iteration)
- Excludes: `__pycache__`, `.git`, `venv`, etc.
- Library stubs enabled for better inference

### `requirements.txt`

Fixed version dependencies for reproducibility. Install with:

```bash
pip install -r requirements.txt
```

## Dataset Format

The expected CSV format contains:

```
Timestamp(ms), I0, I1, I2, ..., I15, NewFeature
```

- **Timestamp**: Either Unix timestamp (float seconds) or format `YYYYMMDD_HH_MM_SS_MS`
- **I0-I15**: Raw sensor channels (0-15)
- **NewFeature**: Ground truth countdown (ms) to next respiratory node

The preprocessing pipeline:

1. Loads specific columns (timestamp + 16 features + NewFeature)
2. Renames to internal feature names
3. Filters to selected feature subset
4. Applies MinMax scaling per channel
5. Generates sliding windows of length T=200

## Troubleshooting

### Common Issues

**1. CUDA Out of Memory**

```python
# Reduce batch size in config
config['batch_size'] = 16  # or 8
```

**2. FileNotFoundError for CSV**

- Ensure the dataset file is in the correct path
- Update `data_path` to absolute path if needed
- File must be named exactly: `received_data_2min_2_filter_with_marks_with_timepoints_filtered.csv`

**3. Shape Mismatch Errors**

- Verify `input_dim` matches length of `features_to_use`
- Ensure all feature names exist in CSV headers
- Check that NewFeature is included in dataset

**4. Poor Convergence (MAE > 100 ms)**

- Increase training epochs (default: 300)
- Adjust learning rate (try `lr=1e-4` or `lr=1e-5`)
- Check data quality: inspect raw signals for artifacts
- Verify feature selection: use correlation analysis to choose best channels

**5. Type Errors with pyright**

- Configuration already disables strict type checking
- If issues persist, edit `pyrightconfig.json`: set `"typeCheckingMode": "off"`

## Performance Optimization

To improve training speed:

1. **GPU Acceleration**: Ensure CUDA-compatible PyTorch is installed

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```
2. **Increase num_workers** (if CPU bottleneck):

   ```python
   DataLoader(..., num_workers=8, persistent_workers=True)
   ```
3. **Mixed Precision Training** (FP16):

   - Add `torch.cuda.amp` autocast in `train.py` `_run_epoch` method
4. **Batch Size Tuning**:

   - Larger batch → faster but more memory
   - Smaller batch → better generalization but slower

## Citation

If you use this code in your research, please cite:

```bibtex
@ undergraduateproject{he2025multimodal,
  title={Multimodal Respiratory Signal Acquisition and Prediction of Key Respiratory Nodes Based on STM32F407},
  author={He, Ziteng},
  school={Beijing University of Posts and Telecommunications},
  year={2025/26}
}
```

## License

This project is provided for academic/research purposes only. The hardware design and software are released under MIT License for educational use.

**Clinical Disclaimer**: This system is a research prototype and **not approved for clinical use**. All predictions are based on offline analysis and should not be used for patient monitoring or diagnosis.

## Contact

For questions about this implementation:

- **Project Repository**: [GitHub URL to be added]
- **Author**: He Ziteng (BUPT Student No. 2022213196)
- **Supervision**: [Supervisor information]

---

*Generated: 2026-04-14 | Model version: 0717 | Python 3.10+*
