"""
data_loader.py
数据加载与班次定义工具模块
供问题1、问题2、问题3共享使用
"""

import numpy as np
import pandas as pd


def load_demand_data(csv_path="附件1.csv"):
    """
    加载需求数据（从附件1的CSV文件读取）
    
    参数:
        csv_path: CSV文件路径
    
    返回:
        demand: np.array [group, day, hour] 三维数组
            - group: 0~9 (小组编号)
            - day: 0~9 (天数)
            - hour: 0~10 对应 8:00~18:00
        hours_list: 小时列表 [8, 9, 10, ..., 18]
    """
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", header=1)
        
        days = sorted(df["天"].unique())
        hours_labels = df["小时"].unique()
        hours_list = [int(h.split(":")[0]) for h in hours_labels]
        
        num_groups = 10
        num_days = len(days)
        num_hours = len(hours_labels)
        
        result = np.zeros((num_groups, num_days, num_hours), dtype=int)
        
        for day_idx, d in enumerate(days):
            for hour_idx, h in enumerate(hours_labels):
                row = df[(df["天"] == d) & (df["小时"] == h)]
                for g in range(num_groups):
                    col_name = f"小组{g+1}"
                    result[g, day_idx, hour_idx] = row[col_name].values[0]
        
        print(f"✓ 成功从 {csv_path} 加载需求数据:")
        print(f"  {num_groups}组 × {num_days}天 × {num_hours}小时")
        print(f"  总需求人次: {np.sum(result)}")
        return result, hours_list
    
    except FileNotFoundError:
        print(f"✗ 未找到 {csv_path} 文件，请检查文件路径")
        raise
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        raise


def get_shifts(hours_list=None):
    """
    定义所有有效的班次（两个不重叠的4小时段组合）
    
    在11小时工作窗口内，可能的4小时段起始时间：8,9,10,11,12,13,14,15
    每个4小时段覆盖4个连续小时索引。
    
    不重叠条件：第一个段的结束小时 <= 第二个段的开始小时
    
    参数:
        hours_list: 小时列表，用于兼容性（不使用其值，只用长度）
    
    返回:
        shifts: list of (shift_id, covered_indices)
            - shift_id: 班次编号 (0~9)
            - covered_indices: 覆盖的小时索引列表
    """
    n_hours = 11  # 固定为11小时
    
    # 定义所有可能的4小时段 [start_idx, end_idx) 左闭右开
    four_hour_segments = []
    for start in range(n_hours - 3):  # 最后3个索引不能开始4小时段
        end = start + 4
        four_hour_segments.append((start, list(range(start, end))))
    
    # 找出所有不重叠的两个段组合
    valid_shifts = []
    shift_id = 0
    for i in range(len(four_hour_segments)):
        s1_start, s1_indices = four_hour_segments[i]
        for j in range(i + 1, len(four_hour_segments)):
            s2_start, s2_indices = four_hour_segments[j]
            # 不重叠条件：第一个段的结束 <= 第二个段的开始
            if s1_start + 4 <= s2_start:
                covered = sorted(s1_indices + s2_indices)
                valid_shifts.append((shift_id, covered))
                shift_id += 1
    
    return valid_shifts


def get_shift_description(hours_list=None):
    """
    生成班次的中文描述。
    
    参数:
        hours_list: 小时列表，默认 [8, 9, ..., 18]
    
    返回:
        shift_names: 班次名称列表，如 ["S1(A+E)", "S2(A+F)", ...]
        shift_details: 班次详情列表，如 ["8:00-12:00+12:00-16:00", ...]
    """
    if hours_list is None:
        hours_list = list(range(8, 19))
    
    n_hours = len(hours_list)
    
    # 定义所有4小时段及其标签
    four_hour_segments = []
    for start in range(n_hours - 3):
        end_hour = hours_list[start] + 4
        seg_label = f"{hours_list[start]}:00-{end_hour}:00"
        four_hour_segments.append((start, seg_label))
    
    shift_names = []
    shift_details = []
    shift_id = 0
    
    for i in range(len(four_hour_segments)):
        s1_start, s1_label = four_hour_segments[i]
        for j in range(i + 1, len(four_hour_segments)):
            s2_start, s2_label = four_hour_segments[j]
            if s1_start + 4 <= s2_start:
                detail = f"{s1_label}+{s2_label}"
                name = f"S{shift_id + 1}({s1_label}+{s2_label})"
                shift_names.append(name)
                shift_details.append(detail)
                shift_id += 1
    
    return shift_names, shift_details


def print_shift_info(hours_list=None):
    """打印班次信息的辅助函数"""
    if hours_list is None:
        hours_list = list(range(8, 19))
    
    shifts = get_shifts(hours_list)
    _, details = get_shift_description(hours_list)
    
    print(f"\n班次信息（共 {len(shifts)} 种有效班次）:")
    print(f"{'编号':<8} {'时段组合':<30} {'覆盖小时'}")
    print("-" * 70)
    
    for s_idx, (_, covered) in enumerate(shifts):
        covered_hours = ", ".join([f"{hours_list[h]}:00" for h in covered])
        print(f"S{s_idx+1:<7} {details[s_idx]:<30} {covered_hours}")


if __name__ == "__main__":
    # 测试数据加载
    print("=" * 60)
    print("数据加载模块测试")
    print("=" * 60)
    
    # 测试班次定义
    print_shift_info()
    
    # 测试数据加载
    demand, hours = load_demand_data("../附件1.csv")
    print(f"\n需求数据维度: {demand.shape}")
    print(f"需求范围: [{demand.min()}, {demand.max()}]")
    print(f"总需求: {demand.sum()}")