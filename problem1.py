"""
problem1.py
问题1：每名临时工10天只能服务于同一小组

数学模型：
- 将问题分解为10个独立子问题（每个小组独立求解）
- 每个小组：整数线性规划（ILP），最小化临时工人数
- 约束：满足每小时的用人需求、每人工作8天休息2天、每人每天一个班次

班次类型：
每天工作8小时 = 两个连续4小时的时间段（两段之间可以有间隔）

在11小时工作窗口（8:00-19:00）内，可能的4小时段有8种（A~H）：
  A: 8:00-12:00  (索引0~3)
  B: 9:00-13:00  (索引1~4)
  C: 10:00-14:00 (索引2~5)
  D: 11:00-15:00 (索引3~6)
  E: 12:00-16:00 (索引4~7)
  F: 13:00-17:00 (索引5~8)
  G: 14:00-18:00 (索引6~9)
  H: 15:00-19:00 (索引7~10)

有效班次（两个不重叠的4小时段组合，共10种）：
  S1: A+E = 8:00-12:00 + 12:00-16:00 → 覆盖 [8,9,10,11,12,13,14,15]
  S2: A+F = 8:00-12:00 + 13:00-17:00 → 覆盖 [8,9,10,11,13,14,15,16]
  S3: A+G = 8:00-12:00 + 14:00-18:00 → 覆盖 [8,9,10,11,14,15,16,17]
  S4: A+H = 8:00-12:00 + 15:00-19:00 → 覆盖 [8,9,10,11,15,16,17,18]
  S5: B+F = 9:00-13:00 + 13:00-17:00 → 覆盖 [9,10,11,12,13,14,15,16]
  S6: B+G = 9:00-13:00 + 14:00-18:00 → 覆盖 [9,10,11,12,14,15,16,17]
  S7: B+H = 9:00-13:00 + 15:00-19:00 → 覆盖 [9,10,11,12,15,16,17,18]
  S8: C+G = 10:00-14:00 + 14:00-18:00 → 覆盖 [10,11,12,13,14,15,16,17]
  S9: C+H = 10:00-14:00 + 15:00-19:00 → 覆盖 [10,11,12,13,15,16,17,18]
  S10: D+H = 11:00-15:00 + 15:00-19:00 → 覆盖 [11,12,13,14,15,16,17,18]
"""

import numpy as np
import pandas as pd
from pulp import *
import time


# ===================== 数据加载 =====================

def load_demand_data():
    """
    加载需求数据（从附件1.csv读取）
    返回: demand[group][day][hour] 三维数组
         group: 0~9 (小组编号)
         day: 0~9 (天数)
         hour: 0~10 对应 8:00~18:00
    """
    csv_path = "附件1.csv"
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", header=1)
        # df结构：列=["天","小时","小组1","小组2",...,"小组10"]
        
        days = sorted(df["天"].unique())
        hours = df["小时"].unique()  # 保留原始小时标签
        
        num_groups = 10
        num_days = len(days)
        num_hours = len(hours)
        
        result = np.zeros((num_groups, num_days, num_hours), dtype=int)
        
        for day_idx, d in enumerate(days):
            for hour_idx, h in enumerate(hours):
                row = df[(df["天"] == d) & (df["小时"] == h)]
                for g in range(num_groups):
                    col_name = f"小组{g+1}"
                    result[g, day_idx, hour_idx] = row[col_name].values[0]
        
        # 从小时标签解析小时数值 [8,9,...,18]
        hour_labels = hours  # 如 ["8:00-9:00", "9:00-10:00", ..., "18:00-19:00"]
        hours_list = [int(h.split(":")[0]) for h in hour_labels]
        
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


# ===================== 班次定义（修正版） =====================

def get_shifts(hours_list):
    """
    定义所有有效的班次（两个不重叠的4小时段组合）
    
    在11小时工作窗口内，可能的4小时段起始时间：8,9,10,11,12,13,14,15
    每个4小时段覆盖4个连续索引。
    
    返回: [(shift_id, sorted_covered_indices), ...]
    """
    n_hours = len(hours_list)  # 应为11
    
    # 定义所有可能的4小时段 [start_idx, end_idx) 左闭右开
    four_hour_segments = []
    for start in range(n_hours - 3):  # 最后3小时不能开始4小时段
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
            # (对于索引而言，段1覆盖[start, start+4)，段2覆盖[start2, start2+4))
            # 不重叠 = s1_start+4 <= s2_start
            if s1_start + 4 <= s2_start:
                covered = sorted(s1_indices + s2_indices)
                valid_shifts.append((shift_id, covered))
                shift_id += 1
    
    return valid_shifts


def get_shift_description(hours_list):
    """
    生成班次的中文描述，用于结果展示
    返回: (shift_names_list, shift_detail_list)
    """
    n_hours = len(hours_list)
    four_hour_segments = []
    for start in range(n_hours - 3):
        # hours_list[start] = 开始小时, 结束小时 = hours_list[start] + 4
        # 例如 8:00-12:00,  15:00-19:00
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
                gap = s2_start - (s1_start + 4)
                detail = f"{s1_label}+{s2_label}"
                name = f"S{shift_id+1}"
                shift_names.append(f"{name}({s1_label}+{s2_label})")
                shift_details.append(detail)
                shift_id += 1
    
    return shift_names, shift_details


# ===================== 求解单个小组 =====================

def solve_one_group(group_idx, demand_data, hours_list, time_limit=120):
    """
    求解单个小组的最小临时工人数和排班方案
    使用整数线性规划（ILP），一次性求解
    
    参数:
        group_idx: 小组索引 (0~9)
        demand_data: demand[day][hour] 二维数组
        hours_list: 小时列表
        time_limit: 求解时间限制（秒）
    
    返回:
        result: dict 包含求解结果
    """
    NUM_DAYS = demand_data.shape[0]
    NUM_HOURS = demand_data.shape[1]
    
    # 获取班次定义
    shifts = get_shifts(hours_list)
    NUM_SHIFTS = len(shifts)
    
    # === 计算工人数量上下界 ===
    peak_hourly = np.max(demand_data)
    total_demand = np.sum(demand_data)
    # 每个工人10天工作64小时(8天×8小时)
    min_by_total = int(np.ceil(total_demand / 64))
    N_lower = max(peak_hourly, min_by_total)
    N_upper = N_lower * 3 + 5
    
    print(f"  小组 {group_idx+1}: 班次数={NUM_SHIFTS}, 需求峰值={peak_hourly}, "
          f"总人时={total_demand}, 下界={N_lower}, 上界={N_upper}")
    
    # === 建立ILP模型 ===
    prob = LpProblem(f"Group_{group_idx+1}", LpMinimize)
    
    # 决策变量
    # x[i][s][d]: 工人i在第d天是否上第s种班次 (0/1)
    x = {}
    for i in range(N_upper):
        for s in range(NUM_SHIFTS):
            for d in range(NUM_DAYS):
                x[i, s, d] = LpVariable(f"x_{i}_{s}_{d}", cat=LpBinary)
    
    # 辅助变量：该工人是否被使用
    z = {}
    for i in range(N_upper):
        z[i] = LpVariable(f"z_{i}", cat=LpBinary)
    
    # 目标：最小化使用的工人数
    prob += lpSum([z[i] for i in range(N_upper)])
    
    # === 约束条件 ===
    
    # 约束1: 每天每小时需求必须满足
    for d in range(NUM_DAYS):
        for h_idx in range(NUM_HOURS):
            covering_shifts = [s for s, (_, covered) in enumerate(shifts) if h_idx in covered]
            prob += (
                lpSum([x[i, s, d] for i in range(N_upper) for s in covering_shifts])
                >= demand_data[d, h_idx],
                f"Demand_d{d}_h{h_idx}"
            )
    
    # 约束2: 工人i如果被使用(z[i]=1)，则必须工作8天
    for i in range(N_upper):
        prob += (
            lpSum([x[i, s, d] for s in range(NUM_SHIFTS) for d in range(NUM_DAYS)])
            == 8 * z[i],
            f"WorkDays_i{i}"
        )
    
    # 约束3: 每位工人每天最多上一个班次
    for i in range(N_upper):
        for d in range(NUM_DAYS):
            prob += (
                lpSum([x[i, s, d] for s in range(NUM_SHIFTS)])
                <= z[i],
                f"OneShift_i{i}_d{d}"
            )
    
    # 约束4: 工人编号对称性破缺（提高求解效率）
    for i in range(N_upper - 1):
        prob += (z[i] >= z[i+1], f"Symmetry_i{i}")
    
    # === 求解 ===
    solver = PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    prob.solve(solver)
    
    if LpStatus[prob.status] == "Optimal":
        used_workers = int(value(prob.objective))
        print(f"  ✓ 最优解: {used_workers} 人")
        
        # 提取排班方案
        schedule = np.zeros((used_workers, NUM_DAYS, NUM_SHIFTS), dtype=int)
        actual_workers = 0
        for i in range(N_upper):
            if value(z[i]) > 0.5:
                for d in range(NUM_DAYS):
                    for s in range(NUM_SHIFTS):
                        if value(x[i, s, d]) > 0.5:
                            schedule[actual_workers, d, s] = 1
                actual_workers += 1
                if actual_workers >= used_workers:
                    break
        
        result = {
            "group_idx": group_idx,
            "num_workers": used_workers,
            "schedule": schedule[:used_workers],
            "status": "Optimal"
        }
        return result
    
    else:
        print(f"  ✗ 求解状态: {LpStatus[prob.status]}")
        return None


# ===================== 求解所有小组 =====================

def solve_all_groups(demand_data, hours_list):
    """
    求解所有10个小组
    """
    NUM_GROUPS = demand_data.shape[0]
    all_results = []
    total_workers = 0
    
    print("\n" + "="*60)
    print("开始求解所有小组...")
    print("="*60)
    
    for g in range(NUM_GROUPS):
        print(f"\n{'='*40}")
        print(f"求解小组 {g+1}/10")
        print(f"{'='*40}")
        
        group_demand = demand_data[g]
        
        start_time = time.time()
        result = solve_one_group(g, group_demand, hours_list)
        elapsed = time.time() - start_time
        
        if result is not None:
            all_results.append(result)
            total_workers += result["num_workers"]
            print(f"✓ 小组 {g+1}: 需要 {result['num_workers']} 人 (求解时间: {elapsed:.2f}s)")
        else:
            print(f"✗ 小组 {g+1}: 求解失败")
            all_results.append(None)
    
    return all_results, total_workers


# ===================== 结果展示 =====================

def print_schedule(result, hours_list, demand_data):
    """打印单个小组的详细排班方案"""
    if result is None:
        return
    
    group_idx = result["group_idx"]
    num_workers = result["num_workers"]
    schedule = result["schedule"]
    
    shifts = get_shifts(hours_list)
    shift_names, shift_details = get_shift_description(hours_list)
    
    print(f"\n小组 {group_idx+1} 排班方案（共 {num_workers} 人，{len(shifts)}种班次）:")
    print("-" * 100)
    
    for w in range(min(num_workers, 10)):
        print(f"工人 {w+1:2d}: ", end="")
        work_days = []
        rest_days = []
        for d in range(10):
            shift_worked = -1
            for s in range(len(shifts)):
                if schedule[w, d, s] == 1:
                    shift_worked = s
                    break
            if shift_worked >= 0:
                work_days.append(f"D{d+1}[{shift_details[shift_worked]}]")
            else:
                rest_days.append(f"D{d+1}")
        
        print(f"工作: {', '.join(work_days)}")
        print(f"      休息: {', '.join(rest_days)}")
    
    if num_workers > 10:
        print(f"  ... 共 {num_workers} 名工人，仅展示前10名")
    
    # 验证需求满足情况
    print(f"\n  需求满足验证（抽样检查）:")
    for d in [0, 4, 9]:
        print(f"  Day {d+1}: ", end="")
        for h_idx in range(len(hours_list)):
            covering = 0
            for w in range(num_workers):
                for s, (_, covered) in enumerate(shifts):
                    if schedule[w, d, s] == 1 and h_idx in covered:
                        covering += 1
            demand_val = demand_data[d, h_idx]
            status = "✓" if covering >= demand_val else "✗"
            print(f"{hours_list[h_idx]}:{covering}/{demand_val}{status} ", end="")
        print()


def print_summary(all_results, total_workers, demand_data):
    """打印汇总结果"""
    print("\n" + "="*60)
    print("最终结果汇总")
    print("="*60)
    
    print(f"\n{'小组':<8} {'需求总人时':<12} {'峰值需求':<10} {'最少工人数':<12} {'求解状态':<10}")
    print("-" * 52)
    
    for g, result in enumerate(all_results):
        group_demand = demand_data[g]
        total_hours = np.sum(group_demand)
        peak = np.max(group_demand)
        
        if result is not None:
            status = "✓ 最优"
            print(f"小组{g+1:<6} {total_hours:<12} {peak:<10} {result['num_workers']:<12} {status:<10}")
        else:
            print(f"小组{g+1:<6} {total_hours:<12} {peak:<10} {'无法求解':<12} {'✗':<10}")
    
    print("-" * 52)
    print(f"{'合计':<8} {'':<12} {'':<10} {total_workers:<12} {'':<10}")


# ===================== 主函数 =====================

def main():
    print("="*60)
    print("B题 问题1：临时工招聘与排班优化")
    print("每名临时工10天只能服务于同一小组")
    print("="*60)
    
    # 1. 加载数据
    print("\n[步骤1] 加载需求数据...")
    demand_data, hours_list = load_demand_data()
    print(f"  数据维度: {demand_data.shape}")
    print(f"  小时范围: {hours_list[0]}:00 - {hours_list[-1]}:00")
    print(f"  总需求量: {np.sum(demand_data)} 人时")
    
    # 2. 显示各组需求概况
    print(f"\n[步骤2] 各组需求概况:")
    print(f"{'小组':<8} {'总需求':<8} {'日均需求':<10} {'峰值小时需求':<12} {'峰值小时':<10}")
    print("-" * 48)
    for g in range(demand_data.shape[0]):
        group_data = demand_data[g]
        total = np.sum(group_data)
        daily_avg = total / 10
        peak = np.max(group_data)
        peak_hour_idx = np.unravel_index(np.argmax(group_data), group_data.shape)[1]
        print(f"小组{g+1:<6} {total:<8} {daily_avg:<10.1f} {peak:<12} {hours_list[peak_hour_idx]}:00")
    
    # 3. 显示班次信息
    shifts = get_shifts(hours_list)
    _, shift_details = get_shift_description(hours_list)
    print(f"\n[步骤3] 班次信息（共 {len(shifts)} 种有效班次）:")
    for s_idx, detail in enumerate(shift_details):
        covered_str = ",".join([f"{hours_list[h]}:00" for h in shifts[s_idx][1]])
        print(f"  S{s_idx+1}: {detail} → 覆盖小时: {covered_str}")
    
    # 4. 求解
    print(f"\n[步骤4] 开始求解...")
    all_results, total_workers = solve_all_groups(demand_data, hours_list)
    
    # 5. 显示结果
    print(f"\n[步骤5] 结果展示")
    print_summary(all_results, total_workers, demand_data)
    
    # 打印第一个小组的详细排班方案
    if all_results[0] is not None:
        print(f"\n[步骤6] 小组1排班方案详情")
        print_schedule(all_results[0], hours_list, demand_data[0])
    
    # 保存结果
    print("\n[步骤7] 保存结果...")
    save_results(all_results, total_workers, demand_data, hours_list)
    
    print(f"\n所有求解完成！总需临时工: {total_workers} 人")


def save_results(all_results, total_workers, demand_data, hours_list):
    """保存求解结果为CSV文件"""
    if all_results[0] is None:
        print("  没有有效结果可保存")
        return
    
    # 保存汇总信息
    summary_data = []
    for g, result in enumerate(all_results):
        if result is not None:
            summary_data.append({
                "小组": g + 1,
                "最少工人数": result["num_workers"],
                "需求总人时": int(np.sum(demand_data[g])),
                "峰值需求": int(np.max(demand_data[g]))
            })
    
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv("问题1_汇总结果.csv", index=False, encoding="utf-8-sig")
    
    # 保存小组1的详细排班方案
    if all_results[0] is not None:
        shifts = get_shifts(hours_list)
        _, shift_details = get_shift_description(hours_list)
        
        result = all_results[0]
        schedule_records = []
        for w in range(result["num_workers"]):
            for d in range(10):
                for s in range(len(shifts)):
                    if result["schedule"][w, d, s] == 1:
                        schedule_records.append({
                            "小组": result["group_idx"] + 1,
                            "工人编号": w + 1,
                            "天数": d + 1,
                            "班次详情": shift_details[s]
                        })
        
        if schedule_records:
            df_detail = pd.DataFrame(schedule_records)
            df_detail.to_csv("问题1_小组1排班详情.csv", index=False, encoding="utf-8-sig")
            print(f"  小组1排班详情已保存（{len(schedule_records)} 条记录）")
    
    print("  ✓ 结果已保存")


if __name__ == "__main__":
    main()