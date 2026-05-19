import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
import datetime
from scipy.optimize import linear_sum_assignment

def plot_countdown_analysis(csv_path):
    """
    从CSV文件加载倒计时预测结果，并根据详细要求进行可视化。
    此版本使用两个子图，并直接在I0波形上检测峰值。

    参数:
    csv_path (str): 包含分析数据的CSV文件路径。
    """
    try:
        # 1. 加载并预处理数据
        df = pd.read_csv(csv_path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%Y%m%d_%H_%M_%S_%f')
        print(f"成功加载并解析了 {len(df)} 条数据。")

        # 为X轴创建以秒为单位的时间序列
        df['Elapsed_Seconds'] = (df['Timestamp'] - df['Timestamp'].iloc[0]).dt.total_seconds()

    except FileNotFoundError:
        print(f"错误: 文件未找到 '{csv_path}'")
        return
    except Exception as e:
        print(f"加载或解析文件时出错: {e}")
        return

    # 2. 识别真实峰值
    # 直接在I0波形上使用find_peaks进行检测，更准确
    i0_signal: np.ndarray = df['I0_True'].values
    peaks, _ = find_peaks(i0_signal, height=np.mean(i0_signal), prominence=0.1 * np.max(i0_signal))
    print(f"在I0波形上检测到 {len(peaks)} 个真实峰值。")

    # 3. 寻找峰谷 (Valleys / Local Minima)
    # 查找真实倒计时的峰谷
    true_countdown_vals: np.ndarray = df['Countdown_True'].values
    
    # 特别关注横轴值为0的绿线最低点(当真实倒计时到达0或接近0时)
    near_zero_threshold = 0.05  # 横轴在0±0.05秒范围内的点
    zero_crossing_indices = []
    for i in range(1, len(true_countdown_vals)):
        # 检查是否穿过或接近0值
        if (true_countdown_vals[i-1] > near_zero_threshold and true_countdown_vals[i] <= near_zero_threshold) or \
           (abs(true_countdown_vals[i]) <= near_zero_threshold):
            zero_crossing_indices.append(i)
    
    print(f"检测到 {len(zero_crossing_indices)} 个真实倒计时接近0的点。")
    
    # 查找所有真实倒计时的局部最低点(峰谷)
    true_valley_indices, _ = find_peaks(-true_countdown_vals, distance=50, prominence=0.05)
    print(f"检测到 {len(true_valley_indices)} 个真实倒计时峰谷。")

    # 查找预测倒计时的峰谷 - 调整参数以获取与真实峰谷相近数量的预测峰谷
    pred_countdown_vals: np.ndarray = df['Countdown_Pred'].values
    
    # 动态调整prominence参数以尝试获得与真实峰谷相近数量的预测峰谷
    initial_prominence = 0.05
    prominence_step = 0.01
    max_tries = 20
    tries = 0
    
    pred_valley_indices, _ = find_peaks(-pred_countdown_vals, distance=50, prominence=initial_prominence)
    
    # 调整检测参数，使预测峰谷数量接近真实峰谷数量
    while abs(len(pred_valley_indices) - len(true_valley_indices)) > 3 and tries < max_tries:
        current_prominence = initial_prominence
        
        if len(pred_valley_indices) > len(true_valley_indices):
            # 如果预测峰谷太多，增加prominence以减少检测数量
            current_prominence += prominence_step * tries
        else:
            # 如果预测峰谷太少，减小prominence以增加检测数量
            current_prominence = max(0.01, current_prominence - prominence_step * tries)
            
        pred_valley_indices, _ = find_peaks(-pred_countdown_vals, distance=50, prominence=current_prominence)
        tries += 1
    
    print(f"检测到 {len(pred_valley_indices)} 个预测倒计时峰谷 (经过 {tries} 次调整)。")
    
    # 如果有太多预测峰谷，只保留最显著的几个，使其数量接近真实峰谷数量
    if len(pred_valley_indices) > len(true_valley_indices):
        # 计算每个峰谷的深度（值越小/负值越大表示峰谷越深）
        valley_depths = []
        for idx in pred_valley_indices:
            valley_depths.append((idx, pred_countdown_vals[idx]))
            
        # 按峰谷深度排序（值越小的峰谷越深）
        valley_depths.sort(key=lambda x: x[1])
        
        # 提取排序后的索引，保留最深的几个峰谷
        sorted_indices = [idx for idx, _ in valley_depths]
        pred_valley_indices = np.array(sorted_indices[:len(true_valley_indices)])
    
    # 4. 使用匈牙利算法为每个真实峰谷找到最优匹配的预测峰谷
    matching_valleys = []  # 存储匹配的峰谷对
    
    if len(true_valley_indices) > 0 and len(pred_valley_indices) > 0:
        # 构建成本矩阵 - 每个真实峰谷与每个预测峰谷之间的时间差
        cost_matrix = np.zeros((len(true_valley_indices), len(pred_valley_indices)))
        
        for i, true_idx in enumerate(true_valley_indices):
            true_time = df['Elapsed_Seconds'].iloc[true_idx]
            
            for j, pred_idx in enumerate(pred_valley_indices):
                pred_time = df['Elapsed_Seconds'].iloc[pred_idx]
                time_diff = abs(true_time - pred_time)
                cost_matrix[i, j] = time_diff
        
        # 使用匈牙利算法找到全局最优匹配
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 创建匹配对，并过滤掉时间差过大的匹配
        max_allowed_diff = 0.5  # 可调整的最大允许时间差阈值
        for i, j in zip(row_ind, col_ind):
            true_idx = true_valley_indices[i]
            pred_idx = pred_valley_indices[j]
            time_diff = cost_matrix[i, j]
            
            if time_diff < max_allowed_diff:
                matching_valleys.append((true_idx, pred_idx, time_diff))
    
    print(f"找到 {len(matching_valleys)} 对匹配的峰谷。")

    # 5. 计算评估指标
    y_true_countdown: np.ndarray = df['Countdown_True'].values
    y_pred_countdown: np.ndarray = df['Countdown_Pred'].values


    # 6. 创建包含两个子图的图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10), sharex=True)

    # --- 上子图: I0波形与峰值 ---
    ax1.plot(df['Elapsed_Seconds'], i0_signal, color='blue', alpha=0.9, label='Original I0 Waveform')
    ax1.plot(df['Elapsed_Seconds'].iloc[peaks], i0_signal[peaks], 'x', color='red', markersize=10, mew=2, label=f'True Peaks ({len(peaks)})')
    
    start_time_str = df['Timestamp'].iloc[0].strftime('%Y%m%d_%H_%M_%S_%f')[:-3]
    end_time_str = df['Timestamp'].iloc[-1].strftime('%Y%m%d_%H_%M_%S_%f')[:-3]
    ax1.set_title(f'Original Respiration Waveform (I0) with True Peaks', fontsize=14)
    ax1.set_ylabel('I0 Signal Value', fontsize=12)
    ax1.legend()
    ax1.grid(True)

    # --- 下子图: 倒计时预测对比 ---
    ax2.plot(df['Elapsed_Seconds'], y_true_countdown, color='green', label='True Countdown')
    ax2.plot(df['Elapsed_Seconds'], y_pred_countdown, color='orange', linestyle='--', label='Predicted Countdown')
    
    # 标记所有真实倒计时的峰谷
    true_valley_times = df['Elapsed_Seconds'].iloc[true_valley_indices].values
    true_valley_values = y_true_countdown[true_valley_indices]
    ax2.plot(true_valley_times, true_valley_values, 'o', color='darkgreen', markersize=8, label='True Countdown Valley')
    
    # 标记匹配的预测峰谷
    for true_idx, pred_idx, _ in matching_valleys:
        # 标记真实峰谷及其匹配的预测峰谷
        ax2.plot(df['Elapsed_Seconds'].iloc[pred_idx], y_pred_countdown[pred_idx], 'P', color='purple', markersize=8)
        
        # 连线显示匹配关系
        ax2.plot([df['Elapsed_Seconds'].iloc[true_idx], df['Elapsed_Seconds'].iloc[pred_idx]], 
                 [y_true_countdown[true_idx], y_pred_countdown[pred_idx]], 
                 'k-', linewidth=0.5, alpha=0.5)

    # 单独添加预测峰谷的图例项
    ax2.plot([], [], 'P', color='purple', markersize=8, label='Predicted Countdown Valley')

    # 计算平均时间差 (不再排除大于50ms的差值)
    all_diffs = [diff for _, _, diff in matching_valleys]
    mean_time_diff = np.mean(all_diffs) if all_diffs else 0
    
    # 计算MAE (Mean Absolute Error)
    mae = np.mean(all_diffs) if all_diffs else 0
    
    # 更新标题
    title_text = f'Countdown Prediction vs. True Value\n (Mean Δt = {mean_time_diff*1000:.3f}ms, MAE = {mae*1000:.3f}ms)'
    ax2.set_title(title_text, fontsize=16)
    ax2.set_ylabel('Countdown to Next Peak (s)', fontsize=14)
    ax2.set_xlabel('Time (seconds)', fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True)

    # 在两个子图上绘制与峰值对应的垂直虚线，并标注时间
    for peak_idx in peaks:
        peak_time_sec = df['Elapsed_Seconds'].iloc[peak_idx]
        peak_timestamp = df['Timestamp'].iloc[peak_idx]
        # 绘制垂直虚线
        ax1.axvline(x=peak_time_sec, color='gray', linestyle='--', linewidth=0.9)
        ax2.axvline(x=peak_time_sec, color='gray', linestyle='--', linewidth=0.9)
        # 在下子图的x轴下方空白处添加峰值时间标注，用箭头指向峰值
        time_str = peak_timestamp.strftime('%S.') + peak_timestamp.strftime('%f')[:3]
        ax2.annotate(time_str,
                     xy=(peak_time_sec, ax2.get_ylim()[0]),
                     xytext=(0, -45),
                     textcoords='offset points',
                     ha='center',
                     fontsize=9,
                     color='black',
                     bbox=dict(boxstyle="round,pad=0.2", fc="yellow", ec="none", alpha=0.7),
                     arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.7))

    # 为匹配的峰谷添加时间标注和Δt标注，全部移到下方空白区，用箭头指向点或连线
    for true_idx, pred_idx, time_diff in matching_valleys:
        true_time = df['Elapsed_Seconds'].iloc[true_idx]
        pred_time = df['Elapsed_Seconds'].iloc[pred_idx]
        true_ts = df['Timestamp'].iloc[true_idx]
        true_time_str = true_ts.strftime('%S.') + true_ts.strftime('%f')[:3]
        pred_ts = df['Timestamp'].iloc[pred_idx]
        pred_time_str = pred_ts.strftime('%S.') + pred_ts.strftime('%f')[:3]
        # 标注真实峰谷时间（移到下方空白区）
        ax2.annotate(true_time_str,
                     xy=(true_time, y_true_countdown[true_idx]),
                     xytext=(0, -55),
                     textcoords='offset points',
                     ha='center',
                     fontsize=10,
                     color='darkgreen',
                     arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1, alpha=0.7))
        # 标注预测峰谷时间（移到下方空白区）
        ax2.annotate(pred_time_str,
                     xy=(pred_time, y_pred_countdown[pred_idx]),
                     xytext=(0, -55),
                     textcoords='offset points',
                     ha='center',
                     fontsize=10,
                     color='purple',
                     arrowprops=dict(arrowstyle='->', color='purple', lw=1, alpha=0.7))
        # Δt标注移到连线下方空白区
        mid_x = (true_time + pred_time) / 2
        mid_y = (y_true_countdown[true_idx] + y_pred_countdown[pred_idx]) / 2
        ax2.annotate(f'Δt={time_diff*1000:.1f}ms',
                     xy=(mid_x, mid_y),
                     xytext=(0, -35),
                     textcoords='offset points',
                     ha='center',
                     fontsize=9,
                     color='red',
                     weight='bold',
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="red", alpha=0.5),
                     arrowprops=dict(arrowstyle='->', color='red', lw=1, alpha=0.5))

    # 7. 格式化并保存图表
    plt.tight_layout()
    # 调整布局以确保X轴下方的标注可见
    plt.subplots_adjust(bottom=0.1)
    timestamp_str = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_filename = f'countdown_analysis_plot_{timestamp_str}.png'
    plt.savefig(output_filename, dpi=300)
    print(f"图表已保存为 '{output_filename}'")
    
    plt.show()

if __name__ == '__main__':
    # CSV文件路径
    csv_file_path = r'D:\hzt\毕设\论文\BBC6521_Final_Report_LaTeX_Template_25_26\model\result.csv'
    # 调用绘图函数
    plot_countdown_analysis(csv_file_path) 