import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.signal import find_peaks
import random
import datetime
import os
import pandas as pd
from torch.utils.data import DataLoader, Subset
from dataprocess import RespirationDataProcessor
from model import FullBodyRespirationTransformer
from tqdm import tqdm
from typing import List, Union, Any

# Configuration parameters, consistent with training
config = {
    'data_path': r'received_data_2min_2_filter_with_marks_with_timepoints_filtered.csv',  # Consistent with main.py
    'seq_length': 200,
    'split_ratios': (0.7, 0.15, 0.15),
    'batch_size': 32,  # Consistent with main.py
    'd_model': 384,    # Consistent with main.py
    'nhead': 8,
    'num_layers': 6,
    # Ratio of test set to use for visualization
    'sample_ratio': 0.7
}

# Specify the feature columns to use (remove unnecessary features)
# Keep I0 (airflow), I1 (abdominal pressure), I2 (chest pressure) and NewFeature
features_to_use = ['I0', 'NewFeature']
config['input_dim'] = len(features_to_use)  # Set input dimension according to the number of features used

# Also load timestamp column separately for visualization
timestamp_column = 'timestamp'

# Set output directory
output_dir = '/home/hzt/model0708/outputs'
os.makedirs(output_dir, exist_ok=True)  # Ensure output directory exists


def load_model(device):
    """Load trained Transformer model and set to evaluation mode"""
    print("Loading model...")
    model = FullBodyRespirationTransformer(
        input_dim=config['input_dim'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_layers=config['num_layers'],
        seq_length=config['seq_length']
    ).to(device)
    model_path = os.path.join(output_dir, 'best_model.pth')
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded successfully from: {model_path}")
    return model


def main():
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Define global variables for storing time difference data
    global time_diffs_ms, time_range_filename, avg_abs_time_diff_ms, std_dev_ms, within_30ms, within_25ms
    time_diffs_ms = []
    time_range_filename = ""
    avg_abs_time_diff_ms = 0
    std_dev_ms = 0
    within_30ms = 0
    within_25ms = 0

    # Data preparation
    print("Starting data preparation...")
    with tqdm(total=3, desc="Data processing progress") as pbar:
        pbar.set_description("Loading data")
        processor = RespirationDataProcessor(config['data_path'], config['seq_length'], features_to_use)
        pbar.update(1)

        # Print I0 original range, fix linter error
        i0_all = np.array(processor.raw_df['I0'].values)  # Convert to numpy array first
        i0_min = float(np.min(i0_all))  # Use float to ensure scalar return
        i0_max = float(np.max(i0_all))
        i0_range = i0_max - i0_min
        print(f'I0 Min: {i0_min:.4f}, I0 Max: {i0_max:.4f}, I0 Range: {i0_range:.4f}')

        pbar.set_description("Creating datasets")
        # Use the full dataset instead of just test set
        from torch.utils.data import Dataset

        # Create a dataset containing all data
        full_dataset = processor.create_full_dataset()
        total_samples = len(full_dataset)
        print(f'Full dataset size: {total_samples}')

        # Randomly select 10000 samples for visualization
        segment_length = 10000
        if segment_length >= total_samples:
            sample_indices = range(total_samples)
            print(f'Visualization segment length ({segment_length}) >= dataset size ({total_samples}), using entire dataset.')
        else:
            start_idx = random.randint(0, total_samples - segment_length)
            sample_indices = range(start_idx, start_idx + segment_length)
            print(f'Randomly selected visualization segment: from index {start_idx} to {start_idx + segment_length}, {segment_length} samples')

        sampled_set = Subset(full_dataset, list(sample_indices))
        pbar.update(1)

        pbar.set_description("Creating data loader")
        # Data loader
        data_loader = DataLoader(sampled_set, batch_size=config['batch_size'], shuffle=False)
        pbar.update(1)

    # Load model
    model = load_model(device)

    # Batch prediction
    print("Starting model prediction...")
    all_preds_norm = []
    all_trues_norm = []
    with torch.no_grad():
        for inputs, targets in tqdm(data_loader, desc="Model prediction progress", unit="batch"):
            inputs = inputs.to(device)
            preds = model(inputs).cpu().numpy()
            all_preds_norm.append(preds)
            all_trues_norm.append(targets.numpy())
    all_preds_norm = np.concatenate(all_preds_norm, axis=0)
    all_trues_norm = np.concatenate(all_trues_norm, axis=0)
    print(f"Prediction complete: processed {len(all_trues_norm)} samples")

    # Get original timestamp data
    print("Getting timestamp data...")
    # Get original timestamps corresponding to samples
    original_indices = [idx + config['seq_length'] for idx in sample_indices]

    # Read original CSV file to get timestamps
    try:
        # Read CSV file
        raw_df = pd.read_csv(config['data_path'])
        # Check CSV file column names
        if raw_df.columns[0] == 'Timestamp(ms)':
            # If first column is named Timestamp(ms), use it as timestamp
            raw_timestamps = raw_df.iloc[original_indices, 0].values
            print(f"Using CSV file's first column 'Timestamp(ms)' as timestamp data")
        else:
            # Check available column names
            print(f"Warning: CSV file first column is not 'Timestamp(ms)', column name: {raw_df.columns[0]}")
            raw_timestamps = raw_df.iloc[original_indices, 0].values
            print(f"Using first column as timestamp data")
    except Exception as e:
        print(f"Error reading timestamps: {e}")
        # Use sequence numbers as fallback timestamps
        raw_timestamps = np.array(original_indices)
        print(f"Using sample indices as fallback timestamps")

    # If timestamps are numeric, try to convert to readable time
    try:
        # Check if numeric timestamp (Unix timestamp)
        numeric_timestamps = raw_timestamps.astype(float)
        # Convert to datetime objects
        time_labels = [datetime.datetime.fromtimestamp(ts) for ts in numeric_timestamps]
        use_datetime = True
    except (ValueError, TypeError):
        # If conversion fails, try to parse specific format timestamp
        time_labels = []
        formatted_time_labels = []  # Store formatted time labels (seconds.milliseconds)
        use_datetime = False

        for ts in raw_timestamps:
            ts_str = str(ts)
            try:
                # Try to parse timestamp format 20250701_14_52_18_729
                parts = ts_str.split('_')
                if len(parts) >= 5:
                    # Only need seconds and milliseconds
                    second = int(parts[3])
                    ms = int(parts[4]) if len(parts) > 4 else 0

                    # Store as string format: seconds.milliseconds
                    formatted_label = f"{second}.{ms:03d}"
                    formatted_time_labels.append(formatted_label)
                    time_labels.append(ts)  # Keep original timestamp for other processing
                else:
                    formatted_time_labels.append(ts_str)
                    time_labels.append(ts)
            except Exception:
                formatted_time_labels.append(ts_str)
                time_labels.append(ts)

    # Generate current timestamp (for filename)
    timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    # Data post-processing and evaluation
    print("Performing data post-processing and evaluation...")
    with tqdm(total=5, desc="Post-processing progress") as pbar:
        pbar.set_description("Inverse normalization")
        # Only inverse normalize NewFeature channel (index 1, since we use 2 features)
        scaler_new_feature = processor.scalers['NewFeature']
        y_true_norm = all_trues_norm[:, 1]  # NewFeature index in feature list
        y_pred_norm = all_preds_norm[:, 1]  # NewFeature index in feature list
        y_true = scaler_new_feature.inverse_transform(y_true_norm.reshape(-1, 1)).flatten()
        y_pred = scaler_new_feature.inverse_transform(y_pred_norm.reshape(-1, 1)).flatten()

        # Inverse normalize I0 channel (index 0, first position in features_to_use)
        scaler_i0 = processor.scalers['I0']
        i0_true_norm = all_trues_norm[:, 0]
        i0_true = scaler_i0.inverse_transform(i0_true_norm.reshape(-1, 1)).flatten()
        pbar.update(1)

        # Generate and save comparison CSV file
        pbar.set_description("Generating comparison CSV")

        # Get original Value1 (corresponding to I0) values from raw CSV for comparison
        try:
            # Use Value1 column from previously read raw data
            original_i0_values = raw_df.iloc[original_indices, 1].values  # Value1 is 2nd column (index 1) in CSV
            print(f"Retrieved {len(original_i0_values)} Value1 values from original data for comparison")

            # Create output DataFrame with original Value1 values
            output_df = pd.DataFrame({
                'Timestamp': raw_timestamps,
                'Value1_Raw': original_i0_values,  # Original Value1 from CSV
                'I0_True': i0_true,                # I0 after model inverse normalization
                'Countdown_True': y_true,
                'Countdown_Pred': y_pred
            })

        except Exception as e:
            print(f"Error getting original Value1 values: {e}, outputting only inverse normalized values")
            # If failed to get original values, use only inverse normalized values
            output_df = pd.DataFrame({
                'Timestamp': raw_timestamps,
                'I0_True': i0_true,
                'Countdown_True': y_true,
                'Countdown_Pred': y_pred
            })

        output_csv_path = os.path.join(output_dir, f'prediction_comparison_{timestamp_str}.csv')
        output_df.to_csv(output_csv_path, index=False)
        print(f"Prediction comparison file saved to: {output_csv_path}")
        pbar.update(1)

        # Find peaks
        #pbar.set_description("Finding peaks within every 10 seconds")

        # Ensure data is numpy array to avoid type errors
        # y_pred_np = np.asarray(y_pred, dtype=np.float64)

        # Use scipy.signal.find_peaks to find all local maxima
        #true_peaks_idx, true_peaks_props = find_peaks(y_true_np, height=0, prominence=0.05*np.max(y_true_np))
        #pred_peaks_idx, pred_peaks_props = find_peaks(y_pred_np, height=0, prominence=0.05*np.max(y_pred_np))

        # Get peak heights
        #true_peaks_heights = true_peaks_props['peak_heights']
        #pred_peaks_heights = pred_peaks_props['peak_heights']

        # Calculate 10-second window size - assuming we know the sampling rate
        # If exact sampling rate is unknown, can estimate from timestamps
        # Assuming timestamps are uniformly distributed
        #if use_datetime and len(time_labels) >= 2:
            #time_diff = (time_labels[1] - time_labels[0]).total_seconds()
            #if time_diff > 0:
                #samples_per_second = 1.0 / time_diff
                #window_size = int(10 * samples_per_second)  # 10 seconds in samples
            #else:
                #window_size = 10  # Default value
        #else:
            #window_size = 10  # Default window size

        #print(f"Number of samples per 10-second window: {window_size}")

        # Group by windows and find highest peak in each window
        #num_windows = int(np.ceil(len(y_true) / window_size))

        #true_local_maxima = []
        #pred_local_maxima = []

        # Process each window
        #for i in range(num_windows):
            #start_idx = i * window_size
            #end_idx = min((i + 1) * window_size, len(y_true))

            # Get peak indices within this window
            #window_true_peaks = [idx for idx in true_peaks_idx if start_idx <= idx < end_idx]
            #window_pred_peaks = [idx for idx in pred_peaks_idx if start_idx <= idx < end_idx]

            # If window has peaks, select the highest peak
            #if window_true_peaks:
                #window_heights = [y_true[idx] for idx in window_true_peaks]
                #max_height_idx = np.argmax(window_heights)
                #true_local_maxima.append(window_true_peaks[max_height_idx])

            #if window_pred_peaks:
            #    window_heights = [y_pred[idx] for idx in window_pred_peaks]
            #    max_height_idx = np.argmax(window_heights)
            #    pred_local_maxima.append(window_pred_peaks[max_height_idx])

        # Get values of all local peaks
        #true_peaks_values = [y_true[idx] for idx in true_local_maxima]
        #pred_peaks_values = [y_pred[idx] for idx in pred_local_maxima]

        # Collect all peak information
        #all_peaks_data = []
        #peaks_by_window = {}

        # Add peaks from true data
        #for i, (idx, value) in enumerate(zip(true_local_maxima, true_peaks_values)):
            #window = i+1
            #peak_time = time_labels[idx]

            #if isinstance(peak_time, datetime.datetime):
                #time_str = peak_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:23]  # Precision to milliseconds
                #timestamp_ms = peak_time.timestamp() * 1000  # Convert to millisecond timestamp
            #else:
                #time_str = str(peak_time)
                #try:
                    # Try to parse timestamp format 20250701_14_52_18_729
                    #parts = time_str.split('_')
                    #if len(parts) >= 5:
                        #date_str = parts[0]
                        #hour = int(parts[1])
                        #minute = int(parts[2])
                        #second = int(parts[3])
                        #ms = int(parts[4]) if len(parts) > 4 else 0

                        #year = int(date_str[:4])
                        #month = int(date_str[4:6])
                        #day = int(date_str[6:8])

                        #dt = datetime.datetime(year, month, day, hour, minute, second, ms*1000)
                        #timestamp_ms = dt.timestamp() * 1000
                    #else:
                        #timestamp_ms = float(time_str) * 1000
                #except:
                    #timestamp_ms = idx * 1000  # Use index as fallback timestamp

            # Store window data for later difference calculation
            #if window not in peaks_by_window:
                #peaks_by_window[window] = {'true': {}, 'pred': {}}

            #peaks_by_window[window]['true'] = {
            #    'index': idx,
            #    'value': value,
            #    'time_str': time_str,
            #    'timestamp_ms': timestamp_ms
            #}

        # Add peaks from predicted data
        #for i, (idx, value) in enumerate(zip(pred_local_maxima, pred_peaks_values)):
            #window = i+1
            #peak_time = time_labels[idx]

            #if isinstance(peak_time, datetime.datetime):
                #time_str = peak_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:23]  # Precision to milliseconds
                #timestamp_ms = peak_time.timestamp() * 1000  # Convert to millisecond timestamp
            #else:
                #time_str = str(peak_time)
                #try:
                    # Try to parse timestamp format 20250701_14_52_18_729
                    #parts = time_str.split('_')
                    #if len(parts) >= 5:
                        #date_str = parts[0]
                        #hour = int(parts[1])
                        #minute = int(parts[2])
                        #second = int(parts[3])
                        #ms = int(parts[4]) if len(parts) > 4 else 0

                        #year = int(date_str[:4])
                        #month = int(date_str[4:6])
                        #day = int(date_str[6:8])

                        #dt = datetime.datetime(year, month, day, hour, minute, second, ms*1000)
                        #timestamp_ms = dt.timestamp() * 1000
                    #else:
                        #timestamp_ms = float(time_str) * 1000
                #except:
                    #timestamp_ms = idx * 1000  # Use index as fallback timestamp

            # Store window data for later difference calculation
            #if window not in peaks_by_window:
                #peaks_by_window[window] = {'true': {}, 'pred': {}}

            #peaks_by_window[window]['pred'] = {
                #'index': idx,
                #'value': value,
                #'time_str': time_str,
                #'timestamp_ms': timestamp_ms
            #}

        # Calculate time difference and value difference for each window
        #time_diffs_ms = []
        #time_diffs_abs_ms = []
        #time_diffs_squared_ms = []  # Squared difference for standard deviation
        #time_diffs_positive = []  # Positive difference (predicted time later than actual)
        #time_diffs_negative = []  # Negative difference (predicted time earlier than actual)

        # Build more detailed data table
        # detailed_peaks_data = []

        #for window, data in peaks_by_window.items():
            #if 'true' in data and 'pred' in data and data['true'] and data['pred']:
              #  #true_data = data['true']
               # pred_data = data['pred']

                # Calculate time difference (milliseconds)
              #  #time_diff_ms = pred_data['timestamp_ms'] - true_data['timestamp_ms']
              # # time_diffs_ms.append(time_diff_ms)
              # # time_diffs_abs_ms.append(abs(time_diff_ms))
               # time_diffs_squared_ms.append(time_diff_ms * time_diff_ms)

                # Separate positive and negative time differences
                #if time_diff_ms > 0:
                #    time_diffs_positive.append(time_diff_ms)
                #elif time_diff_ms < 0:
                #    time_diffs_negative.append(abs(time_diff_ms))

                #detailed_peaks_data.append({
                #    'Window': window,
                #    'True Time': true_data['time_str'],
                #    'True Index': true_data['index'],
                #    'Predicted Time': pred_data['time_str'],
                #    'Predicted Index': pred_data['index'],
                #    'Time Diff (ms)': round(time_diff_ms, 3)
                #})

        # Calculate statistics
        #if time_diffs_ms:
            #avg_time_diff_ms = sum(time_diffs_ms) / len(time_diffs_ms)
            #avg_abs_time_diff_ms = sum(time_diffs_abs_ms) / len(time_diffs_abs_ms)
            #max_time_diff_ms = max(time_diffs_abs_ms)
            #min_time_diff_ms = min(time_diffs_abs_ms)

            # Calculate standard deviation
            #variance_ms = sum(time_diffs_squared_ms) / len(time_diffs_ms) - (avg_time_diff_ms * avg_time_diff_ms)
            #std_dev_ms = np.sqrt(variance_ms) if variance_ms > 0 else 0

            # Calculate percentage within 30ms and 25ms confidence region
            #within_30ms = sum(1 for diff in time_diffs_abs_ms if diff <= 30) / len(time_diffs_abs_ms) * 100
                    #
            #avg_negative_diff_ms = sum(time_diffs_negative) / len(time_diffs_negative) if time_diffs_negative else 0

            # Save to global variables
            #globals()['time_diffs_ms'] = time_diffs_ms
            #globals()['avg_abs_time_diff_ms'] = avg_abs_time_diff_ms
            #globals()['std_dev_ms'] = std_dev_ms
            #globals()['within_30ms'] = within_30ms
            #globals()['within_25ms'] = within_25ms

            # Output statistics
            #print(f"\nPeak time difference statistics:")
            #print(f"Average time difference: {avg_time_diff_ms:.3f} ms")
            #print(f"Average absolute time difference: {avg_abs_time_diff_ms:.3f} ms")
            #print(f"Maximum time difference: {max_time_diff_ms:.3f} ms")
            #print(f"Minimum time difference: {min_time_diff_ms:.3f} ms")
            #print(f"Time difference standard deviation: {std_dev_ms:.3f} ms")
            #print(f"Confidence region within 30ms: {within_30ms:.2f}%")
            #print(f"Confidence region within 25ms: {within_25ms:.2f}%")
            #print(f"Average positive time difference (predicted later than actual): {avg_positive_diff_ms:.3f} ms")
            #print(f"Average negative time difference (predicted earlier than actual): {avg_negative_diff_ms:.3f} ms")

        # Export to CSV - detailed peak analysis (with differences)
        # detailed_df = pd.DataFrame(detailed_peaks_data)
        # detailed

        # Create statistics table
        #if time_diffs_ms:
            #stats_data = {
            #    'Metric': [
            #        'Average time difference (ms)',
            #        'Average absolute time difference (ms)',
            #        'Maximum time difference (ms)',
            #        'Minimum time difference (ms)',
            #        'Time difference standard deviation (ms)',
            #        'Confidence region within 30ms (%)',
            #        'Confidence region within 25ms (%)',
            #        'Average positive time difference (ms)',
            #        'Average negative time difference (ms)'
            #    ],
            #    'Value': [



            #    ]
            #}
            #stats_df = pd.DataFrame(stats_data)
            #stats_csv_path = os.path.join(output_dir, f'peaks_stats_{timestamp_str}.csv')
            #stats_df.to_csv(stats_csv_path, index=False
            #print(f"Peak statistics saved to: {stats_csv_path}")

        #print(f"Detailed peak analysis (with differences) saved to: {detailed_csv_path}")
        #print(f"Analyzed {len(detailed_peaks_data)} peak windows")
        #pbar.update(1)

        #pbar.set_description("Calculating evaluation metrics")
        # Calculate evaluation metrics in original units
        #mse_orig = np.mean((y_pred - y_true) ** 2)
        #rmse_orig = np.sqrt(mse_orig)
        #sse = np.sum((y_pred - y_true) ** 2)
        #sst = np.sum((y_true - np.mean(y_true)) ** 2)
        #rse_orig = sse / sst if sst != 0 else np.nan
        #wape_orig = np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(y_true)) * 100 if np.sum(np.abs(y_true)) != 0 else np.nan
        #pbar.update(1)

        # Print original unit metrics
        #print(f"Original unit RMSE: {rmse_orig:.4f}")
        #print(f"Original unit RSE: {rse_orig:.4f}")
        #print(f"Original unit WAPE: {wape_orig:.2f}%")

        #pbar.set_description("Calculating error distribution")
        # Calculate error distribution
        #errors = np.abs(y_pred - y_true)
        #pbar.update(1)

        # Generate timestamp
        # timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') # This line is removed as timestamp_str is now global
                #pbar.set_description("Evaluation complete")
        #pbar.update(1)

    # Visualization
    #print("Starting visualization...")
    # Ensure output directory exists
    #os.makedirs(output_dir, exist_ok=True)

    # Ensure peak variables are defined to prevent reference errors
    #if 'true_local_maxima' not in locals():
        #true_local_maxima = []
        #true_peaks_values = []
        #pred_local_maxima = []
        #pred_peaks_values = []

    # Visualize error distribution histogram - changed to time difference distribution
    #if time_diffs_ms:
        #plt.figure(figsize=(8, 4))
        #plt.hist(time_diffs_ms, bins=50)
        #plt.title('Time Difference Distribution (ms)')
        #plt.xlabel('Time Difference (ms)')
        #plt.ylabel('Frequency')
        #plt.axvline(x=0, color='r', linestyle='--')  # Add zero line
        #plt.grid(True)
        #plt.tight_layout()
        #hist_filename = os.path.join(output_dir, f'time_diff_dist_{time_range_filename}_{timestamp_str}.png')
        #plt.savefig(hist_filename, dpi=300, bbox_inches='tight')
        #plt.close()
        #print(f"Time difference distribution saved as '{hist_filename}'")
    #else:
        #print("Warning: No time difference data, skipping time difference distribution generation")

    # Plot waveform comparison
   # plt.figure(figsize=(15, 5))

    # Use indices as X-axis for plotting
    #x_indices = np.arange(len(y_true))
    #plt.plot(x_indices, y_true, label='True Values', linestyle='-')
    #plt.plot(x_indices, y_pred, label='Predicted Values', linestyle='--', alpha=0.8)

    # Mark all local peak points
    #   plt.plot(true_local_maxima, true_peaks_values, 'ro', markersize=8,
             #label=f'

    # Get time range from actual timestamps for title and filename
   # if len(raw_timestamps) > 0:
        #target_start_time = str(raw_timestamps[0])
        #target_end_time = str(raw_timestamps[-1])

        # Format time range info, showing only seconds and milliseconds
        #try:
            #start_parts = target_start_time.split('_')
            #end_parts = target_end_time.split('_')
            #start_seconds = start_parts[3]
            #start_ms = start_parts[4] if len(start_parts) > 4 else "000"
            #end_seconds = end_parts[3]
            #end_ms = end_parts[4] if len(end_parts) > 4 else "000"

            #time_range_str = f"{start_seconds}.{start_ms} - {end_seconds}.{end_ms} sec"
            #time_range_filename = f"{start_seconds}.{start_ms}-{end_seconds}.{end_ms}"
        #except IndexError:
            #time_range_str = "N/A"
            #time_range_filename = "N_A"
    #else:
        #time_range_str = "N/A"
        #time_range_filename = "N_A"

    # Add peak time difference metrics to title
    #title_text = [
       # f'Segment {time_range_str}: True vs Predicted (NewFeature in Original Units)'
   # ]

    # Add time difference statistics to title
   # if time_diffs_ms:
        #title_text.append(f'Avg Time Diff: {avg_abs_time_diff_ms:.3f}ms | Std Dev: {std_dev_ms:.3f}ms')
        #title_text.append(f'30ms CI: {within_30ms:.2f}% | 25ms CI: {within_25ms:.2f}%')

    #plt.title('\n'.join(title_text))

    # Set limited number of ticks to avoid overcrowding
    #tick_step = max(1, len(time_labels) // 10)
    #tick_positions = list(range(0, len(time_labels), tick_step))

    # Generate tick label string list
    #tick_labels = []
    #for i in tick_positions:
        #if i < len(time_labels):
            #label = time_labels[i]
            #if isinstance(label, datetime.datetime):
                #tick_labels.append(label.strftime('%S.%f')[:-3])  # Show only seconds and milliseconds
            #else:
                # Handle string format timestamps
                #label_str = str(label)
                #parts = label_str.split('_')
                #if len(parts) >= 5:  # Format like 20250701_14_52_18_729
                    #second = parts[3]
                    #ms = parts[4]
                    #tick_labels.append(f"{second}.{ms}")  # Show only seconds.milliseconds
                #else:
                    # Other formats, try to extract numeric part
                    #tick_labels.append(label_str)

    # Apply ticks and labels
    #plt.xticks(tick_positions, tick_labels, rotation=45)

    #plt.xlabel('Time (seconds.milliseconds)')
    #plt.ylabel('NewFeature Value (original units)')
    #plt.legend()
    #plt.grid(True)
    #plt.tight_layout()
    # Set output filename to reflect time range
    #           waveform_filename = os.path.join(output_dir, f'test_waveform_orig_{time_range_filename}_{timestamp_str}.png')
    #plt.savefig(waveform_filename, dpi=300, bbox_inches='tight')
    #plt.close()
    #print(f"Waveform comparison saved as '{waveform_filename}'")

    #print("Test script execution complete!")

if __name__ == '__main__':
    main()
