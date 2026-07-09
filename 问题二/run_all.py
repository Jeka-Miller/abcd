"""
run_all.py
问题二主控脚本：数据加载 → 求解 → 生成结果 → 可视化
一键运行所有步骤
"""

import numpy as np
import pandas as pd
import os
import sys
import time

# 确保在问题二目录下运行
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_demand_data, get_shifts, get_shift_description, print_shift_info
from problem2 import solve_problem2, verify_schedule, print_worker_schedule_summary, save_results
from visualize import main as visualize_main


def main():
    """问题二主控流程"""
    t_total_start = time.time()
    
    print("=" * 70)
    print("  B题 问题2：临时工跨天换组排班优化")
    print("  每名临时工一天内只能服务于同一小组，不同天可以换组")
    print("=" * 70)
    
    # ========== 步骤1: 数据加载与分析 ==========
    print("\n" + "=" * 70)
    print("步骤1: 数据加载与分析")
    print("=" * 70)
    
    csv_path = os.path.join('..', '附件1.csv')
    demand_data, hours_list = load_demand_data(csv_path)
    G, D, H = demand_data.shape
    
    print(f"\n数据概况:")
    print(f"  小组数: {G}")
    print(f"  天数: {D}")
    print(f"  每天小时数: {H} ({hours_list[0]}:00 - {hours_list[-1]}:00)")
    print(f"  总需求人时: {int(np.sum(demand_data))}")
    print(f"  单小时最大需求: {int(np.max(demand_data))}")
    print(f"  单组10天总需求范围: {int(np.min(np.sum(demand_data, axis=(1,2))))} - {int(np.max(np.sum(demand_data, axis=(1,2))))}")
    
    # 理论下界分析
    daily_total_demand = np.sum(demand_data, axis=(0, 2))  # 每天总需求
    total_person_hours = np.sum(demand_data)
    peak_all_groups = int(np.max(np.sum(demand_data, axis=0)))  # 所有组同一时间的最大总需求
    lower_bound_by_hours = int(np.ceil(total_person_hours / 64))
    lower_bound = max(peak_all_groups, lower_bound_by_hours)
    
    print(f"\n理论下界分析:")
    print(f"  所有组同时间最大峰值需求: {peak_all_groups} 人")
    print(f"  基于总人时下界 (总人时/64): {lower_bound_by_hours} 人")
    print(f"  综合下界: N >= {lower_bound} 人")
    
    # 打印班次信息
    print_shift_info(hours_list)
    
    # ========== 步骤2: 求解问题2 ==========
    print(f"\n{'='*70}")
    print("步骤2: 求解问题2（两阶段法）")
    print("=" * 70)
    
    t_solve_start = time.time()
    full_schedule, total_workers, daily_results = solve_problem2(demand_data, hours_list)
    t_solve_end = time.time()
    
    if full_schedule is None:
        print("\n✗ 求解失败！请检查错误信息。")
        return
    
    print(f"\n✓ 求解成功！")
    print(f"  最少临时工人数: {total_workers} 人")
    print(f"  理论下界: {lower_bound} 人")
    print(f"  与下界的差距: {total_workers - lower_bound} 人 ({(total_workers/lower_bound - 1)*100:.1f}%)")
    print(f"  求解耗时: {t_solve_end - t_solve_start:.1f} 秒")
    
    # ========== 步骤3: 结果验证 ==========
    print(f"\n{'='*70}")
    print("步骤3: 结果验证")
    print("=" * 70)
    
    coverage = verify_schedule(full_schedule, demand_data, hours_list, total_workers)
    
    # 统计各组覆盖情况
    shifts = get_shifts(hours_list)
    for g in range(G):
        g_coverage = np.zeros((D, H), dtype=int)
        for w in range(total_workers):
            for d in range(D):
                if full_schedule[w][d] is not None:
                    gw, sw = full_schedule[w][d]
                    if gw == g:
                        _, covered = shifts[sw]
                        for h_idx in covered:
                            g_coverage[d, h_idx] += 1
        
        g_demand = demand_data[g]
        undersupply = np.sum(g_coverage < g_demand)
        oversupply = np.sum(g_coverage > g_demand)
        if undersupply == 0:
            print(f"  小组{g+1}: ✓ 全部满足, 超额覆盖 {oversupply} 处")
        else:
            print(f"  小组{g+1}: ✗ 有 {undersupply} 处未满足!")
    
    # ========== 步骤4: 保存结果 ==========
    print(f"\n{'='*70}")
    print("步骤4: 保存结果")
    print("=" * 70)
    
    save_results(full_schedule, total_workers, daily_results, demand_data, hours_list)
    
    # 额外保存分析结果
    analysis_data = {
        "指标": [
            "最少临时工人数",
            "理论下界",
            "与下界差距",
            "总需求人时",
            "所有组同时间峰值需求",
            "阶段1每天最高需求",
            "阶段1每天最低需求",
            "求解总时间(秒)"
        ],
        "数值": [
            total_workers,
            lower_bound,
            total_workers - lower_bound,
            int(np.sum(demand_data)),
            peak_all_groups,
            max(r['num_workers'] for r in daily_results),
            min(r['num_workers'] for r in daily_results),
            round(t_solve_end - t_solve_start, 1)
        ]
    }
    df_analysis = pd.DataFrame(analysis_data)
    df_analysis.to_csv("问题2_分析结果.csv", index=False, encoding="utf-8-sig")
    print(f"  ✓ 分析结果已保存到 问题2_分析结果.csv")
    
    # ========== 步骤5: 打印排班摘要 ==========
    print(f"\n{'='*70}")
    print("步骤5: 排班方案摘要")
    print("=" * 70)
    
    print_worker_schedule_summary(full_schedule, total_workers, hours_list)
    
    # 统计跨组情况
    worker_group_matrix = np.zeros((total_workers, G), dtype=int)
    for w in range(total_workers):
        for d in range(D):
            if full_schedule[w][d] is not None:
                g, _ = full_schedule[w][d]
                worker_group_matrix[w, g] += 1
    
    workers_single_group = np.sum(np.max(worker_group_matrix, axis=1) == 8)
    workers_multi_group = total_workers - workers_single_group
    max_groups = np.max(np.sum(worker_group_matrix > 0, axis=1))
    
    print(f"\n跨组统计:")
    print(f"  只服务于1个组的工人: {workers_single_group} 人 ({workers_single_group/total_workers*100:.1f}%)")
    print(f"  跨组工作工人: {workers_multi_group} 人 ({workers_multi_group/total_workers*100:.1f}%)")
    print(f"  单工人最多跨组数: {max_groups} 个组")
    
    # 统计每天工人工作分布
    print(f"\n每天工人分布:")
    for d in range(D):
        working = sum(1 for w in range(total_workers) if full_schedule[w][d] is not None)
        resting = total_workers - working
        print(f"  第{d+1}天: 工作 {working} 人, 休息 {resting} 人")
    
    # ========== 步骤6: 生成可视化图表 ==========
    print(f"\n{'='*70}")
    print("步骤6: 生成可视化图表")
    print("=" * 70)
    
    try:
        visualize_main(demand_data, hours_list, daily_results, total_workers,
                       csv_dir=os.path.dirname(os.path.abspath(__file__)))
    except Exception as e:
        print(f"  ⚠ 图表生成出错: {e}")
        print(f"  您可以稍后单独运行 visualize.py 生成图表")
    
    # ========== 完成 ==========
    t_total_end = time.time()
    print(f"\n{'='*70}")
    print(f"问题2求解全部完成！")
    print(f"{'='*70}")
    print(f"  ✓ 最少临时工人数: {total_workers} 人")
    print(f"  ✓ 理论下界: {lower_bound} 人")
    print(f"  ✓ 总运行时间: {t_total_end - t_total_start:.1f} 秒")
    print(f"  ✓ 结果文件保存在: {os.path.dirname(os.path.abspath(__file__))}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()