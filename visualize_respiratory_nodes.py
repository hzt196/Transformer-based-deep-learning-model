import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from matplotlib.ticker import MaxNLocator

def detect_respiratory_nodes(flow_data, smooth=True, window_length=11, polyorder=2):
    """
    Detect four key respiratory nodes:
    1. Expiration start: Flow curve crosses zero line from negative to positive
    2. Expiration end: Flow curve reaches positive peak and starts to decrease
    3. Inspiration start: Flow curve crosses zero line from positive to negative
    4. Inspiration end: Flow curve reaches negative peak and starts to increase
    
    Parameters:
    flow_data -- flow data sequence
    smooth -- whether to smooth the data
    window_length -- smoothing window length (must be odd)
    polyorder -- polynomial fitting order
    
    Returns:
    Dictionary containing indices of each node type
    """
    # Smooth data if needed
    if smooth:
        flow_data_smooth = savgol_filter(flow_data, window_length, polyorder)
    else:
        flow_data_smooth = flow_data
    
    # Initialize node index lists
    expiration_start = []  # Expiration start
    expiration_end = []    # Expiration end
    inspiration_start = [] # Inspiration start
    inspiration_end = []   # Inspiration end
    
    # Find all zero crossings
    for i in range(1, len(flow_data_smooth)):
        if (flow_data_smooth[i-1] < 0 and flow_data_smooth[i] >= 0):
            # Expiration start: negative to positive
            expiration_start.append(i)
        elif (flow_data_smooth[i-1] >= 0 and flow_data_smooth[i] < 0):
            # Inspiration start: positive to negative
            inspiration_start.append(i)
    
    # Detect positive peaks (expiration end) and negative peaks (inspiration end)
    # Set minimum peak height and distance to avoid detecting noise
    positive_peaks, _ = find_peaks(flow_data_smooth, height=0.1*max(flow_data_smooth), distance=20)
    negative_peaks, _ = find_peaks(-flow_data_smooth, height=0.1*max(-flow_data_smooth), distance=20)
    
    # For each expiration phase, find its end point (after positive peak starts to decrease)
    for start_idx in expiration_start:
        # Find first positive peak after current expiration start
        next_peaks = [p for p in positive_peaks if p > start_idx]
        if next_peaks:
            expiration_end.append(next_peaks[0])
    
    # For each inspiration phase, find its end point (after negative peak starts to increase)
    for start_idx in inspiration_start:
        # Find first negative peak after current inspiration start
        next_peaks = [p for p in negative_peaks if p > start_idx]
        if next_peaks:
            inspiration_end.append(next_peaks[0])
    
    return {
        'expiration_start': expiration_start,
        'expiration_end': expiration_end,
        'inspiration_start': inspiration_start,
        'inspiration_end': inspiration_end,
        'smooth_data': flow_data_smooth
    }

def main():
    # Load data
    file_path = 'data with countdowm/received_data_2min_2_filter_with_marks_with_timepoints_filtered.csv'
    print(f"Reading file: {file_path}")
    
    try:
        # Read CSV file
        df = pd.read_csv(file_path)
        
        # View first few rows to understand structure
        print("First 5 rows of data:")
        print(df.head())
        
        # Get first 10000 flow data points (value1 column)
        flow_data = df['Value1'].values[:10000]
        
        # Assume sampling rate of 100 Hz (typical for respiratory data)
        sampling_rate = 100  # Hz
        
        # Generate time axis in seconds
        time_axis = np.arange(len(flow_data)) / sampling_rate
        
        # Detect respiratory nodes
        nodes = detect_respiratory_nodes(flow_data, smooth=True)
        
        # Create figure with two subplots: original data and smoothed data
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), sharex=True)
        
        # First subplot: original data
        ax1.plot(time_axis, flow_data, 'b-', label='Original Flow Curve')
        ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax1.set_title('Original Flow Curve', fontsize=16)
        ax1.set_ylabel('Flow Value', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=12)
        
        # Second subplot: smoothed data and node markers
        ax2.plot(time_axis, nodes['smooth_data'], 'g-', label='Smoothed Flow Curve')
        ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        
        # Mark each node type
        if nodes['expiration_start']:
            exp_start_times = [time_axis[i] for i in nodes['expiration_start']]
            ax2.scatter(exp_start_times, 
                       nodes['smooth_data'][nodes['expiration_start']], 
                       color='green', s=200, marker='^', label='Expiration Start')
        
        if nodes['expiration_end']:
            exp_end_times = [time_axis[i] for i in nodes['expiration_end']]
            ax2.scatter(exp_end_times, 
                       nodes['smooth_data'][nodes['expiration_end']], 
                       color='red', s=200, marker='v', label='Expiration End')
        
        if nodes['inspiration_start']:
            insp_start_times = [time_axis[i] for i in nodes['inspiration_start']]
            ax2.scatter(insp_start_times, 
                       nodes['smooth_data'][nodes['inspiration_start']], 
                       color='cyan', s=200, marker='>', label='Inspiration Start')
        
        if nodes['inspiration_end']:
            insp_end_times = [time_axis[i] for i in nodes['inspiration_end']]
            ax2.scatter(insp_end_times, 
                       nodes['smooth_data'][nodes['inspiration_end']], 
                       color='magenta', s=200, marker='<', label='Inspiration End')
        
        # Add cycle number annotations
        for i in range(min(len(nodes['expiration_start']), len(nodes['expiration_end']), 
                          len(nodes['inspiration_start']), len(nodes['inspiration_end']))):
            if i < len(nodes['expiration_start']) and i < len(nodes['expiration_end']) and \
               i < len(nodes['inspiration_start']) and i < len(nodes['inspiration_end']):
                # Only process complete respiratory cycles with all four nodes
                cycle_indices = [nodes['expiration_start'][i], nodes['expiration_end'][i], 
                                nodes['inspiration_start'][i], nodes['inspiration_end'][i]]
                
                if all(idx < len(nodes['smooth_data']) for idx in cycle_indices):
                    # Mark cycle number
                    ax2.text(time_axis[nodes['expiration_start'][i]], 
                           nodes['smooth_data'][nodes['expiration_start'][i]] + 0.1, 
                           f'Cycle {i+1}', 
                           fontsize=8, ha='center')
        
        ax2.set_title('Smoothed Flow Curve with Respiratory Nodes', fontsize=16)
        ax2.set_xlabel('Time (seconds)', fontsize=12)
        ax2.set_ylabel('Flow Value', fontsize=12)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right', fontsize=12)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save high-resolution figure
        plt.savefig('respiratory_nodes_visualization.png', dpi=300, bbox_inches='tight')
        
        # Show figure
        plt.show()
        
        # Output node statistics
        print("\n--- Detected Node Statistics ---")
        print(f"Number of expiration start points: {len(nodes['expiration_start'])}")
        print(f"Number of expiration end points: {len(nodes['expiration_end'])}")
        print(f"Number of inspiration start points: {len(nodes['inspiration_start'])}")
        print(f"Number of inspiration end points: {len(nodes['inspiration_end'])}")
        
        # Calculate duration of each complete respiratory cycle (in seconds)
        complete_cycles = min(len(nodes['expiration_start']), len(nodes['inspiration_end']))
        if complete_cycles > 0:
            cycle_durations = []
            for i in range(complete_cycles-1):
                duration_points = nodes['expiration_start'][i+1] - nodes['expiration_start'][i]
                duration_seconds = duration_points / sampling_rate
                cycle_durations.append(duration_seconds)
            
            if cycle_durations:
                avg_duration = np.mean(cycle_durations)
                print(f"\nAverage respiratory cycle duration: {avg_duration:.2f} seconds")
                print(f"Estimated respiratory rate: {60/avg_duration:.2f} breaths/minute")
        
    except Exception as e:
        print(f"Error processing data: {e}")

if __name__ == "__main__":
    main() 