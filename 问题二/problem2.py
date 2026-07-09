"""
problem2.py
问题2：每名临时工一天内只能服务于同一小组，但不同天可以换组

求解策略：两阶段法
  - 阶段1（每日独立优化）：对每一天，求解满足所有10个小组需求的最小工人数及班次安排
  - 阶段2（跨天工人分配）：将10天的工作任务分配给工人，确保每人工作8天休息2天

这种方法将大规模ILP分解为可处理的子问题，同时保证高质量的解。
"""

import numpy as np
import pandas as pd
from pulp import *
import time
import sys
import os

# 导入本地 data_loader 模块
from data_loader import load_demand_data, get_shifts, get_shift_description


# ===================== 阶段1：每日独立优化 =====================

def solve_one_day(demand_day, hours_list, time_limit=60):
    """
    对某一天，求解满足所有10个小组需求的最小工人数及班次安排。
    
    参数:
        demand_day: shape=(G, H) — 该天的需求数据
        hours_list: 小时列表
        time_limit: 求解时间限制
    
    返回:
        daily_result: dict {
            'num_workers': 当天所需工人数,
            'assignments': [(group_idx, shift_idx), ...] — 每个工人的(组,班次)
        }
    """
    G = demand_day.shape[0]     # 小组数 = 10
    H = demand_day.shape[1]     # 小时数 = 11
    
    shifts = get_shifts(hours_list)
    S = len(shifts)             # 班次数 = 10
    
    # 计算该天所需工人的上下界
    daily_peak = int(np.max(np.sum(demand_day, axis=0)))  # 所有组同一小时的最大总需求
    daily_total = int(np.sum(demand_day))                   # 该天总人时
    N_L = max(daily_peak, int(np.ceil(daily_total / 8)))   # 每个工人贡献8人时/天
    N_U = N_L * 2 + 10  # 给一定余量
    
    print(f"    当天需求: 峰值={daily_peak}, 总人时={daily_total}, "
          f"工人下界={N_L}, 上界={N_U}")
    
    # 建立ILP模型
    prob = LpProblem(f"Day_Optimization", LpMinimize)
    
    # 决策变量 x[w][g][s]: 工人w是否在第g组上第s种班次
    x = {}
    for w in range(N_U):
        for g in range(G):
            for s in range(S):
                x[w, g, s] = LpVariable(f"x_{w}_{g}_{s}", cat=LpBinary)
    
    # 工人是否被使用
    z = {}
    for w in range(N_U):
        z[w] = LpVariable(f"z_{w}", cat=LpBinary)
    
    # 目标：最小化当天使用的工人数
    prob += lpSum([z[w] for w in range(N_U)])
    
    # 约束1: 每组每小时需求满足
    for g in range(G):
        for h_idx in range(H):
            covering_shifts = [s for s, (_, covered) in enumerate(shifts) if h_idx in covered]
            prob += (
                lpSum([x[w, g, s] for w in range(N_U) for s in covering_shifts])
                >= demand_day[g, h_idx],
                f"Demand_g{g}_h{h_idx}"
            )
    
    # 约束2: 每个工人每天最多一个班次（自动限定在一个组）
    for w in range(N_U):
        prob += (
            lpSum([x[w, g, s] for g in range(G) for s in range(S)]) <= z[w],
            f"OneShift_w{w}"
        )
    
    # 约束3: 对称性破缺
    for w in range(N_U - 1):
        prob += (z[w] >= z[w + 1], f"Symmetry_w{w}")
    
    # 求解
    solver = PULP_CBC_CMD(msg=False, timeLimit=time_limit)
    prob.solve(solver)
    
    if LpStatus[prob.status] == "Optimal":
        used = int(value(prob.objective))
        print(f"    ✓ 当天需要 {used} 名工人")
        
        # 提取分配方案
        assignments = []
        for w in range(used):
            assigned = False
            for g in range(G):
                for s in range(S):
                    if value(x[w, g, s]) > 0.5:
                        assignments.append((g, s))
                        assigned = True
                        break
                if assigned:
                    break
        
        return {'num_workers': used, 'assignments': assignments}
    
    else:
        print(f"    ✗ 求解状态: {LpStatus[prob.status]}")
        return None


def solve_all_days(demand_data, hours_list):
    """
    对10天分别求解每日最优排班。
    返回每天的分配结果。
    """
    G, D, H = demand_data.shape
    daily_results = []
    
    print("\n" + "=" * 60)
    print("阶段1：逐日独立优化（每天10组同时优化）")
    print("=" * 60)
    
    for d in range(D):
        print(f"\n  第{d+1}天:")
        t0 = time.time()
        result = solve_one_day(demand_data[:, d, :], hours_list)
        elapsed = time.time() - t0
        
        if result is None:
            print(f"  ✗ 第{d+1}天求解失败！")
            return None
        
        result['day'] = d
        result['solve_time'] = elapsed
        daily_results.append(result)
    
    return daily_results


# ===================== 阶段2：跨天工人分配 =====================

def assign_workers_across_days(daily_results, days=10, work_days_per_worker=8):
    """
    将10天的工作任务分配给工人。
    
    已知：每天需要 N_d 个工人（每人一个组-班次任务）
    目标：分配工人使得每人恰好工作 work_days_per_worker 天，休息 days - work_days_per_worker 天
    
    由于阶段1已保证每天的需求被满足，阶段2的核心是：
    1. 确定最少需要的工人总数 N
    2. 将每天的任务分配给具体工人
    3. 确保每人工作恰好8天
    
    最小工人数理论下界：
      N >= max_d N_d （某天需要的最大工人数）
      N >= ceil(sum_d N_d / 8) （总人天数 / 每人工作天数）
    
    这是一个二分图匹配问题，可使用ILP或贪心算法求解。
    这里使用ILP进行精确分配。
    
    参数:
        daily_results: 阶段1的结果列表
        days: 总天数
        work_days_per_worker: 每人需要工作的天数
    
    返回:
        worker_assignments: 每个工人在每天被分配到的(组,班次)或None(休息)
        total_workers: 总工人数
    """
    print("\n" + "=" * 60)
    print("阶段2：跨天工人分配（确保每人工作8天休息2天）")
    print("=" * 60)
    
    N_d_list = [r['num_workers'] for r in daily_results]
    total_worker_days = sum(N_d_list)
    
    # 计算最少工人数下界
    N_lower = max(max(N_d_list), int(np.ceil(total_worker_days / work_days_per_worker)))
    N_upper = int(np.ceil(total_worker_days / work_days_per_worker)) * 3 // 2 + 10  # 给余量
    
    print(f"  每天工人需求: {N_d_list}")
    print(f"  总工作人天数: {total_worker_days}")
    print(f"  工人数下界 N >= max(max_d N_d, ceil(total/8)) = {N_lower}")
    print(f"  工人数上界 N <= {N_upper}")
    
    # 使用ILP求解最优分配
    prob = LpProblem("Worker_Assignment", LpMinimize)
    
    # 决策变量
    # y[w][d] = 1 表示工人w在第d天工作
    y = {}
    for w in range(N_upper):
        for d in range(days):
            y[w, d] = LpVariable(f"y_{w}_{d}", cat=LpBinary)
    
    # 工人是否被雇佣
    z = {}
    for w in range(N_upper):
        z[w] = LpVariable(f"z_{w}", cat=LpBinary)
    
    # 目标：最小化工人的雇佣数
    prob += lpSum([z[w] for w in range(N_upper)])
    
    # 约束1: 每天恰好需要 N_d[d] 个工人工作
    for d in range(days):
        prob += (
            lpSum([y[w, d] for w in range(N_upper)]) == N_d_list[d],
            f"DayDemand_d{d}"
        )
    
    # 约束2: 每个被雇佣的工人恰好工作 work_days_per_worker 天
    for w in range(N_upper):
        prob += (
            lpSum([y[w, d] for d in range(days)]) == work_days_per_worker * z[w],
            f"WorkDays_w{w}"
        )
    
    # 约束3: 对称性破缺
    for w in range(N_upper - 1):
        prob += (z[w] >= z[w + 1], f"Symmetry_w{w}")
    
    # 求解
    solver = PULP_CBC_CMD(msg=False, timeLimit=120)
    prob.solve(solver)
    
    if LpStatus[prob.status] == "Optimal":
        total_workers = int(value(prob.objective))
        print(f"  ✓ 最少需要 {total_workers} 名工人（理论下界={N_lower}）")
        
        # 提取每个工人每天的安排
        worker_schedule = {}  # worker_schedule[w][d] = 是否工作
        for w in range(total_workers):
            worker_schedule[w] = []
            for d in range(days):
                worker_schedule[w].append(int(value(y[w, d]) > 0.5))
        
        return worker_schedule, total_workers
    else:
        print(f"  ✗ 求解状态: {LpStatus[prob.status]}")
        return None, None


def build_full_schedule(daily_results, worker_schedule, total_workers, hours_list):
    """
    构建完整的排班方案：
    将每天的(组,班次)任务与工人的工作安排匹配起来。
    
    对于每天d：
    - daily_results[d]['assignments'] 列出了当天 N_d 个(组,班次)
    - worker_schedule 列出了哪些工人在该天工作
    - 我们需要将前 N_d 个分配好的工人映射到具体的(组,班次)
    
    分配策略：按顺序匹配（工人编号小的先分配当天的任务）
    """
    G = 10
    D = 10
    S = len(get_shifts(hours_list))  # 10
    
    # full_schedule[worker][day] = (group_idx, shift_idx) or None
    full_schedule = {}
    
    for w in range(total_workers):
        full_schedule[w] = [None] * D
    
    # 对每天进行分配
    for d in range(D):
        assignments = daily_results[d]['assignments']  # [(g, s), ...] 共 N_d 个
        worker_idx = 0  # 遍历当天要工作的工人
        
        for w in range(total_workers):
            if worker_schedule[w][d] == 1:
                # 该工人在第d天工作，分配assignments[idx]
                if worker_idx < len(assignments):
                    g, s = assignments[worker_idx]
                    full_schedule[w][d] = (g, s)
                    worker_idx += 1
    
    return full_schedule


# ===================== 主求解函数 =====================

def solve_problem2(demand_data, hours_list):
    """
    求解问题2的主函数。
    
    返回:
        full_schedule: 每个工人每天的(组,班次)安排
        total_workers: 总工人数
        daily_results: 阶段1的结果
    """
    print("=" * 60)
    print("B题 问题2：临时工可跨天换组（同一天内固定组）")
    print("=" * 60)
    
    # 阶段1：逐日优化
    daily_results = solve_all_days(demand_data, hours_list)
    if daily_results is None:
        return None, None, None
    
    # 阶段2：跨天工人分配
    worker_schedule, total_workers = assign_workers_across_days(daily_results)
    if worker_schedule is None:
        return None, None, daily_results
    
    # 构建完整排班
    full_schedule = build_full_schedule(daily_results, worker_schedule, 
                                         total_workers, hours_list)
    
    return full_schedule, total_workers, daily_results


# ===================== 结果保存与展示 =====================

def verify_schedule(full_schedule, demand_data, hours_list, total_workers):
    """验证排班方案是否满足所有需求"""
    shifts = get_shifts(hours_list)
    G, D, H = demand_data.shape
    
    errors = []
    coverage = np.zeros((G, D, H), dtype=int)
    
    for w in range(total_workers):
        for d in range(D):
            if full_schedule[w][d] is not None:
                g, s = full_schedule[w][d]
                _, covered = shifts[s]
                for h_idx in covered:
                    coverage[g, d, h_idx] += 1
    
    for g in range(G):
        for d in range(D):
            for h in range(H):
                if coverage[g, d, h] < demand_data[g, d, h]:
                    errors.append((g, d, h, coverage[g, d, h], demand_data[g, d, h]))
    
    if errors:
        print(f"\n  ⚠ 需求未满足: {len(errors)} 处")
        for g, d, h, cov, dem in errors[:10]:
            print(f"    小组{g+1} 第{d+1}天 {h+8}:00: 覆盖={cov}, 需求={dem}")
    else:
        print(f"  ✓ 所有需求均已满足！")
    
    return coverage


def print_worker_schedule_summary(full_schedule, total_workers, hours_list):
    """打印排班摘要"""
    _, shift_details = get_shift_description(hours_list)
    
    print(f"\n{'='*80}")
    print(f"排班方案摘要（共 {total_workers} 名工人）")
    print(f"{'='*80}")
    
    # 统计每个工人在各组工作的天数
    for w in range(min(total_workers, 15)):
        work_days = []
        rest_days = []
        group_days = {}
        
        for d in range(10):
            if full_schedule[w][d] is not None:
                g, s = full_schedule[w][d]
                work_days.append(f"D{d+1}:G{g+1}[{shift_details[s]}]")
                group_days[g + 1] = group_days.get(g + 1, 0) + 1
            else:
                rest_days.append(f"D{d+1}")
        
        group_summary = ", ".join([f"G{g}:{cnt}天" for g, cnt in sorted(group_days.items())])
        print(f"\n工人{w+1:2d}:")
        print(f"  各组工作天数: {group_summary}")
        print(f"  工作: " + " | ".join(work_days))
        print(f"  休息: {', '.join(rest_days)}")
    
    if total_workers > 15:
        print(f"\n  ... 共 {total_workers} 名工人，仅展示前15名")


def save_results(full_schedule, total_workers, daily_results, demand_data, hours_list):
    """保存结果到CSV文件"""
    
    # 1. 保存汇总结果
    summary_data = {
        "问题": "问题2",
        "总工人数": total_workers,
        "总需求人时": int(np.sum(demand_data)),
        "每天工人需求": str([r['num_workers'] for r in daily_results]),
        "最高单天需求": max(r['num_workers'] for r in daily_results),
        "求解时间": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    df_summary = pd.DataFrame([summary_data])
    df_summary.to_csv("问题2_汇总结果.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ 汇总结果已保存到 问题2_汇总结果.csv")
    
    # 2. 保存详细排班方案
    _, shift_details = get_shift_description(hours_list)
    
    schedule_records = []
    for w in range(total_workers):
        for d in range(10):
            if full_schedule[w][d] is not None:
                g, s = full_schedule[w][d]
                schedule_records.append({
                    "工人编号": w + 1,
                    "天数": d + 1,
                    "小组": g + 1,
                    "班次": shift_details[s],
                    "班次编号": s + 1
                })
    
    df_detail = pd.DataFrame(schedule_records)
    df_detail.to_csv("问题2_排班详情.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ 排班详情已保存到 问题2_排班详情.csv（{len(schedule_records)} 条记录）")
    
    # 3. 保存每个工人在各组的工作天数统计
    worker_group_stats = []
    for w in range(total_workers):
        group_counts = {}
        for d in range(10):
            if full_schedule[w][d] is not None:
                g, _ = full_schedule[w][d]
                group_counts[g + 1] = group_counts.get(g + 1, 0) + 1
        
        for g in range(1, 11):
            worker_group_stats.append({
                "工人编号": w + 1,
                "小组": g,
                "工作天数": group_counts.get(g, 0)
            })
    
    df_wgs = pd.DataFrame(worker_group_stats)
    df_wgs.to_csv("问题2_工人跨组统计.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ 工人跨组统计已保存到 问题2_工人跨组统计.csv")
    
    # 4. 保存每日各组覆盖情况
    shifts = get_shifts(hours_list)
    coverage_records = []
    for d in range(10):
        for g in range(10):
            for h in range(11):
                covering = 0
                for w in range(total_workers):
                    if full_schedule[w][d] is not None:
                        gw, sw = full_schedule[w][d]
                        if gw == g:
                            _, covered = shifts[sw]
                            if h in covered:
                                covering += 1
                coverage_records.append({
                    "天数": d + 1,
                    "小组": g + 1,
                    "小时": h + 8,
                    "覆盖人数": covering,
                    "需求人数": int(demand_data[g, d, h])
                })
    
    df_cov = pd.DataFrame(coverage_records)
    df_cov.to_csv("问题2_覆盖验证.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ 覆盖验证数据已保存到 问题2_覆盖验证.csv")


def main():
    """主函数"""
    t_start = time.time()
    
    # 1. 加载数据（使用父目录的附件1.csv）
    csv_path = os.path.join(os.path.dirname(__file__), '..', '附件1.csv')
    demand_data, hours_list = load_demand_data(csv_path)
    G, D, H = demand_data.shape
    print(f"数据维度: {G}组 × {D}天 × {H}小时")
    print(f"总需求: {int(np.sum(demand_data))} 人时")
    
    # 2. 求解问题2
    full_schedule, total_workers, daily_results = solve_problem2(demand_data, hours_list)
    
    if full_schedule is None:
        print("求解失败！")
        return
    
    # 3. 验证结果
    print(f"\n{'='*60}")
    print("结果验证")
    print(f"{'='*60}")
    coverage = verify_schedule(full_schedule, demand_data, hours_list, total_workers)
    
    # 4. 打印摘要
    print_worker_schedule_summary(full_schedule, total_workers, hours_list)
    
    # 5. 保存结果
    print(f"\n{'='*60}")
    print("保存结果")
    print(f"{'='*60}")
    save_results(full_schedule, total_workers, daily_results, demand_data, hours_list)
    
    t_total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"问题2求解完成！")
    print(f"最少临时工人数: {total_workers} 人")
    print(f"总求解时间: {t_total:.1f} 秒")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()