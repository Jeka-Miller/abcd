"""
generate_data.py
生成附件1的示例需求数据：10个小组在10天中每天每小时（8:00-19:00）所需临时工人数
由于没有原始附件，这里生成符合实际的模拟数据
数据特征：
- 每个小组需求不同（有高峰/低谷差异）
- 每天需求有波动
- 每小时需求不均匀（中午可能低谷，早晚偏多）
"""

import numpy as np
import pandas as pd

# 设置随机种子保证可复现
np.random.seed(42)

# 10个小组 × 10天 × 11小时
NUM_GROUPS = 10
NUM_DAYS = 10
NUM_HOURS = 11  # 8:00~18:00（19:00前最后一小时）

hours = list(range(8, 19))  # [8,9,10,11,12,13,14,15,16,17,18]
days = list(range(1, 11))
groups = list(range(1, 11))

# 为每个小组生成基础需求模式
# 不同小组有不同的平均需求水平和时变模式
group_base_demand = {
    1:  [3, 4, 5, 6, 5, 4, 3, 2, 2, 1, 1],   # 组1：上午高峰
    2:  [2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2],   # 组2：下午高峰（中午持续高）
    3:  [5, 5, 4, 3, 2, 2, 3, 4, 5, 5, 4],   # 组3：早晚双高峰
    4:  [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5],   # 组4：下午到傍晚高峰
    5:  [4, 5, 6, 7, 6, 5, 4, 3, 2, 2, 1],   # 组5：上午高峰递减
    6:  [2, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2],   # 组6：中午高峰
    7:  [6, 7, 6, 5, 4, 3, 2, 2, 3, 4, 5],   # 组7：早晨+傍晚双高峰
    8:  [1, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6],   # 组8：持续上升型
    9:  [3, 3, 4, 5, 6, 6, 5, 4, 3, 2, 2],   # 组9：中午高峰
    10: [2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4],   # 组10：下午偏多
}

# 添加每日波动（±1浮动）和随机扰动
data = np.zeros((NUM_GROUPS, NUM_DAYS, NUM_HOURS), dtype=int)

for g in range(1, NUM_GROUPS + 1):
    base = np.array(group_base_demand[g])
    for d in range(1, NUM_DAYS + 1):
        # 天波动因子：不同天需求略有不同（±20%）
        day_factor = 1.0 + 0.1 * np.sin(d * 0.8) + 0.05 * np.random.randn()
        for h_idx in range(NUM_HOURS):
            # 基本值 = 基础模式 × 天因子 + 随机噪声
            val = base[h_idx] * day_factor + np.random.randint(-1, 2)
            val = max(1, int(round(val)))  # 确保至少1人
            data[g-1, d-1, h_idx] = val

# 保存为 CSV 文件
# 格式：行=小组，列=天_小时 (如 D1_H8)
columns = [f"D{d}_H{h}" for d in days for h in hours]
df = pd.DataFrame(
    data.reshape(NUM_GROUPS, -1),
    index=[f"小组{g}" for g in groups],
    columns=columns
)
df.to_csv("附件1_需求数据.csv", encoding="utf-8-sig")
print("需求数据已保存到 附件1_需求数据.csv")
print(f"数据形状: {data.shape}")
print(f"总需求人次: {data.sum()}")

# 显示统计摘要
print("\n=== 各组日均需求统计 ===")
for g in range(NUM_GROUPS):
    group_total = data[g].sum()
    print(f"小组{g+1}: 10天总需求={group_total}, 日均={group_total/10:.1f}")

# 保存为更友好的格式（按天-小组-小时维度）
records = []
for g in range(NUM_GROUPS):
    for d in range(NUM_DAYS):
        for h_idx, h in enumerate(hours):
            records.append({
                "小组": g + 1,
                "天数": d + 1,
                "小时": h,
                "需求人数": data[g, d, h_idx]
            })
df_detail = pd.DataFrame(records)
df_detail.to_csv("附件1_需求详细数据.csv", index=False, encoding="utf-8-sig")
print("\n详细数据已保存到 附件1_需求详细数据.csv")