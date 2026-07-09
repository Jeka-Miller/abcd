"""
visualize.py
问题2结果可视化
生成图表用于论文展示
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
import sys

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 150
matplotlib.rcParams['savefig.dpi'] = 300
matplotlib.rcParams['savefig.bbox'] = 'tight'

# 导入本地 data_loader 模块
from data_loader import load_demand_data, get_shifts, get_shift_description


def set_output_dir():
    """确保输出目录存在"""
    output_dir = os.path.join(os.path.dirname(__file__), '图表输出')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_daily_worker_demand(daily_results, output_dir):
    """
    图1: 每天所需工人数（阶段1结果）
    展示10天每天最少需要的工人数
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    days = list(range(1, 11))
    worker_counts = [r['num_workers'] for r in daily_results]
    
    # 柱状图
    bars = ax.bar(days, worker_counts, color='steelblue', edgecolor='white', alpha=0.85)
    
    # 在柱子上标注数值
    for bar, val in zip(bars, worker_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 添加水平参考线
    max_workers = max(worker_counts)
    ax.axhline(y=max_workers, color='red', linestyle='--', linewidth=1, alpha=0.7,
               label=f'最大单天需求: {max_workers}人')
    
    ax.set_xlabel('天数', fontsize=12)
    ax.set_ylabel('所需工人数（人）', fontsize=12)
    ax.set_title('问题2阶段1：每天所需最少工人数', fontsize=14, fontweight='bold')
    ax.set_xticks(days)
    ax.set_ylim(0, max_workers * 1.2)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图1_每日工人需求.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图1_每日工人需求.pdf'))
    print(f"  ✓ 已保存: 图1_每日工人需求")
    plt.close(fig)


def plot_hourly_demand_heatmap(demand_data, hours_list, output_dir):
    """
    图2: 10组×10天×11小时需求热力图
    展示所有组的总需求时间分布
    """
    # 计算所有10组每天每小时的总需求
    total_by_day_hour = np.sum(demand_data, axis=0)  # shape: (D, H)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    days_labels = [f'第{d}天' for d in range(1, 11)]
    hours_labels = [f'{h}:00' for h in hours_list]
    
    im = ax.imshow(total_by_day_hour.T, aspect='auto', cmap='YlOrRd', origin='lower')
    
    # 添加数值标注
    for d in range(10):
        for h in range(11):
            val = total_by_day_hour[d, h]
            ax.text(d, h, f'{val}', ha='center', va='center', fontsize=7,
                    color='white' if val > np.max(total_by_day_hour) * 0.6 else 'black')
    
    ax.set_xticks(range(10))
    ax.set_xticklabels(days_labels, rotation=45, ha='right')
    ax.set_yticks(range(11))
    ax.set_yticklabels(hours_labels)
    
    plt.colorbar(im, ax=ax, label='总需求人数（10组合计）')
    ax.set_title('所有小组每天每小时总需求人数热力图', fontsize=14, fontweight='bold')
    ax.set_xlabel('天数', fontsize=12)
    ax.set_ylabel('小时', fontsize=12)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图2_总需求热力图.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图2_总需求热力图.pdf'))
    print(f"  ✓ 已保存: 图2_总需求热力图")
    plt.close(fig)


def plot_group_demand_comparison(demand_data, hours_list, output_dir):
    """
    图3: 各组10天平均需求对比
    展示不同小组的需求模式差异
    """
    # 每组10天的平均每小时需求
    group_avg = np.mean(demand_data, axis=1)  # shape: (G, H)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    hours_labels = [f'{h}:00' for h in hours_list]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for g in range(10):
        ax.plot(hours_list, group_avg[g], 'o-', color=colors[g], linewidth=1.5,
                markersize=5, label=f'小组{g+1}', alpha=0.8)
    
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel('平均需求人数（人/小时）', fontsize=12)
    ax.set_title('各小组10天平均每小时需求曲线对比', fontsize=14, fontweight='bold')
    ax.set_xticks(hours_list)
    ax.set_xticklabels(hours_labels, rotation=45)
    ax.legend(loc='upper left', ncol=5, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图3_各组需求曲线对比.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图3_各组需求曲线对比.pdf'))
    print(f"  ✓ 已保存: 图3_各组需求曲线对比")
    plt.close(fig)


def plot_worker_cross_group_heatmap(worker_group_stats_csv, total_workers, output_dir):
    """
    图4: 工人跨组工作热力图
    展示每个工人在各组工作的天数分布
    """
    try:
        df = pd.read_csv(worker_group_stats_csv, encoding='utf-8-sig')
    except FileNotFoundError:
        print(f"  ⚠ 未找到 {worker_group_stats_csv}，跳过图4")
        return
    
    # 转换为矩阵 [worker, group]
    heatmap_data = np.zeros((total_workers, 10))
    for _, row in df.iterrows():
        w = int(row['工人编号']) - 1
        g = int(row['小组']) - 1
        heatmap_data[w, g] = row['工作天数']
    
    fig, ax = plt.subplots(figsize=(14, max(8, total_workers * 0.3)))
    
    im = ax.imshow(heatmap_data, aspect='auto', cmap='Blues', origin='upper',
                   vmin=0, vmax=8)
    
    # 显示有限数量的工人标签（如果工人太多）
    if total_workers <= 30:
        tick_step = 1
    elif total_workers <= 60:
        tick_step = 2
    else:
        tick_step = 5
    
    worker_ticks = list(range(0, total_workers, tick_step))
    ax.set_yticks(worker_ticks)
    ax.set_yticklabels([f'工人{i+1}' for i in worker_ticks], fontsize=8)
    
    ax.set_xticks(range(10))
    ax.set_xticklabels([f'小组{g+1}' for g in range(10)], fontsize=9)
    
    plt.colorbar(im, ax=ax, label='工作天数')
    ax.set_title('问题2：工人跨组工作天数分布', fontsize=14, fontweight='bold')
    ax.set_xlabel('小组', fontsize=12)
    ax.set_ylabel('工人编号', fontsize=12)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图4_工人跨组热力图.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图4_工人跨组热力图.pdf'))
    print(f"  ✓ 已保存: 图4_工人跨组热力图")
    plt.close(fig)


def plot_daily_group_coverage(coverage_csv, output_dir):
    """
    图5: 每日各组覆盖验证图
    展示某天的覆盖人数 vs 需求人数
    """
    try:
        df = pd.read_csv(coverage_csv, encoding='utf-8-sig')
    except FileNotFoundError:
        print(f"  ⚠ 未找到 {coverage_csv}，跳过图5")
        return
    
    # 选择第1天和第5天和第10天做示例
    selected_days = [1, 5, 10]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, day in enumerate(selected_days):
        ax = axes[idx]
        day_data = df[df['天数'] == day]
        
        for g in range(1, 11):
            g_data = day_data[day_data['小组'] == g]
            hours = g_data['小时'].values
            demand = g_data['需求人数'].values
            coverage = g_data['覆盖人数'].values
            
            ax.plot(hours, demand, 'o-', linewidth=1, markersize=3, alpha=0.5,
                   label=f'G{g}需求' if idx == 0 else '', color=plt.cm.tab10(g-1))
            ax.plot(hours, coverage, 's--', linewidth=1, markersize=3, alpha=0.7,
                   label=f'G{g}覆盖' if idx == 0 else '', color=plt.cm.tab10(g-1))
        
        ax.set_title(f'第{day}天覆盖验证', fontsize=12, fontweight='bold')
        ax.set_xlabel('时间', fontsize=10)
        ax.set_ylabel('人数', fontsize=10)
        ax.set_xticks([8, 10, 12, 14, 16, 18])
        ax.grid(True, alpha=0.3)
    
    # 只在一个子图中显示图例
    handles, labels = axes[0].get_legend_handles_labels()
    unique_labels = []
    unique_handles = []
    for h, l in zip(handles, labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)
    
    fig.legend(unique_handles[:12], unique_labels[:12], loc='lower center', 
               ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.05))
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图5_覆盖验证.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(output_dir, '图5_覆盖验证.pdf'), bbox_inches='tight')
    print(f"  ✓ 已保存: 图5_覆盖验证")
    plt.close(fig)


def plot_comparison_with_problem1(problem1_csv, total_workers_p2, output_dir):
    """
    图6: 问题1 vs 问题2 工人数对比
    """
    try:
        df_p1 = pd.read_csv(problem1_csv, encoding='utf-8-sig')
    except FileNotFoundError:
        print(f"  ⚠ 未找到 {problem1_csv}，使用占位数据")
        # 使用虚拟数据
        df_p1 = pd.DataFrame({
            '小组': list(range(1, 11)),
            '最少工人数': [30, 35, 28, 32, 29, 27, 31, 33, 26, 30]  # 占位
        })
    
    p1_total = df_p1['最少工人数'].sum()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    groups = df_p1['小组'].values
    p1_values = df_p1['最少工人数'].values
    
    x = np.arange(len(groups))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, p1_values, width, label=f'问题1（各组独立）∑={p1_total}人',
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, [p1_total / 10] * 10, width, 
                   label=f'问题2（全局优化）总人数={total_workers_p2}人',
                   color='coral', alpha=0.8)
    
    # 标注数值
    for bar, val in zip(bars1, p1_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                str(int(val)), ha='center', va='bottom', fontsize=9)
    
    # 添加总人数对比文本
    savings = p1_total - total_workers_p2
    savings_pct = savings / p1_total * 100
    ax.text(0.98, 0.95, f'问题1总计: {p1_total}人\n问题2总计: {total_workers_p2}人\n节省: {savings}人 ({savings_pct:.1f}%)',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            horizontalalignment='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlabel('小组编号', fontsize=12)
    ax.set_ylabel('工人数（人）', fontsize=12)
    ax.set_title('问题1 vs 问题2 所需临时工人数对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'小组{g}' for g in groups])
    ax.legend(loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图6_问题1vs问题2对比.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图6_问题1vs问题2对比.pdf'))
    print(f"  ✓ 已保存: 图6_问题1vs问题2对比")
    plt.close(fig)


def plot_shift_distribution(schedule_csv, total_workers, output_dir):
    """
    图7: 班次使用频率统计
    """
    try:
        df = pd.read_csv(schedule_csv, encoding='utf-8-sig')
    except FileNotFoundError:
        print(f"  ⚠ 未找到 {schedule_csv}，跳过图7")
        return
    
    shift_counts = df['班次'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    shift_labels = shift_counts.index.tolist()
    counts = shift_counts.values
    
    bars = ax.bar(range(len(shift_labels)), counts, color='teal', alpha=0.8, edgecolor='white')
    
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(val), ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('班次类型', fontsize=12)
    ax.set_ylabel('使用次数', fontsize=12)
    ax.set_title('问题2：各班次使用频率统计', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(shift_labels)))
    ax.set_xticklabels(shift_labels, rotation=45, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图7_班次使用频率.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图7_班次使用频率.pdf'))
    print(f"  ✓ 已保存: 图7_班次使用频率")
    plt.close(fig)


def plot_rest_day_distribution(schedule_csv, total_workers, output_dir):
    """
    图8: 工人休息日分布
    """
    try:
        df = pd.read_csv(schedule_csv, encoding='utf-8-sig')
    except FileNotFoundError:
        print(f"  ⚠ 未找到 {schedule_csv}，跳过图8")
        return
    
    # 计算每个工人每天是否工作
    worker_work_days = {}
    for _, row in df.iterrows():
        w = int(row['工人编号']) - 1
        d = int(row['天数']) - 1
        if w not in worker_work_days:
            worker_work_days[w] = set()
        worker_work_days[w].add(d)
    
    # 统计每天的休息人数
    rest_by_day = {d: 0 for d in range(10)}
    for w in range(total_workers):
        work_days = worker_work_days.get(w, set())
        for d in range(10):
            if d not in work_days:
                rest_by_day[d] += 1
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    days = list(range(1, 11))
    rest_counts = [rest_by_day[d] for d in range(10)]
    
    bars = ax.bar(days, rest_counts, color='lightcoral', edgecolor='white', alpha=0.85)
    
    for bar, val in zip(bars, rest_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('天数', fontsize=12)
    ax.set_ylabel('休息人数（人）', fontsize=12)
    ax.set_title('问题2：每天休息的工人数分布', fontsize=14, fontweight='bold')
    ax.set_xticks(days)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '图8_休息日分布.png'), dpi=300)
    fig.savefig(os.path.join(output_dir, '图8_休息日分布.pdf'))
    print(f"  ✓ 已保存: 图8_休息日分布")
    plt.close(fig)


def main(demand_data, hours_list, daily_results, total_workers,
         csv_dir="."):
    """
    主函数：生成所有可视化图表
    
    参数:
        demand_data: 需求数据数组
        hours_list: 小时列表
        daily_results: 阶段1结果
        total_workers: 总工人数
        csv_dir: CSV结果文件目录
    """
    print("\n" + "=" * 60)
    print("生成可视化图表")
    print("=" * 60)
    
    output_dir = set_output_dir()
    print(f"图表输出目录: {output_dir}\n")
    
    # 图1: 每日工人需求
    plot_daily_worker_demand(daily_results, output_dir)
    
    # 图2: 总需求热力图
    plot_hourly_demand_heatmap(demand_data, hours_list, output_dir)
    
    # 图3: 各组需求曲线对比
    plot_group_demand_comparison(demand_data, hours_list, output_dir)
    
    # 图4: 工人跨组热力图
    worker_group_csv = os.path.join(csv_dir, '问题2_工人跨组统计.csv')
    plot_worker_cross_group_heatmap(worker_group_csv, total_workers, output_dir)
    
    # 图5: 覆盖验证
    coverage_csv = os.path.join(csv_dir, '问题2_覆盖验证.csv')
    plot_daily_group_coverage(coverage_csv, output_dir)
    
    # 图6: 问题1 vs 问题2 对比
    problem1_csv = os.path.join(csv_dir, '..', '问题1_汇总结果.csv')
    plot_comparison_with_problem1(problem1_csv, total_workers, output_dir)
    
    # 图7: 班次使用频率
    schedule_csv = os.path.join(csv_dir, '问题2_排班详情.csv')
    plot_shift_distribution(schedule_csv, total_workers, output_dir)
    
    # 图8: 休息日分布
    plot_rest_day_distribution(schedule_csv, total_workers, output_dir)
    
    print(f"\n{'='*60}")
    print(f"所有图表已生成到: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # 独立运行测试
    csv_path = os.path.join(os.path.dirname(__file__), '..', '附件1.csv')
    demand_data, hours_list = load_demand_data(csv_path)
    
    # 使用模拟的daily_results进行测试
    daily_results = [{'num_workers': 150 + i * 5} for i in range(10)]
    
    main(demand_data, hours_list, daily_results, 180, 
         csv_dir=os.path.dirname(__file__))