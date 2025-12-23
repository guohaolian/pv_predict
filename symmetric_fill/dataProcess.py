# import pandas as pd
# import numpy as np
# # 读取CSV文件
# df = pd.read_csv('pv_data.csv')
# # 选择两列数据，例如列名为'A'和'B'
# column_a = df['timestamp'].values
# column_b = df['Power'].values
# # 将两列数据组合成一个NumPy数组
# combined_data = np.column_stack((column_a, column_b))
# # 显示组合后的数据
# print(combined_data)
# # 找到所有 Power 不等于 0 的行
# non_zero_power = df[df['Power'] != 0]
# df['timestamp'] = pd.to_datetime(df['timestamp'])
# # 遍历整个 DataFrame
# for index, row in df.iterrows():
#     if row['Power'] == 0:
#         # # 随机选择一行 Power 不等于 0 的数据
#         # if not non_zero_power.empty:
#         #     random_row = non_zero_power.sample(n=1)
#         #     # 用随机选择的 Power 值填充当前行的 Power
#         #     df.at[index, 'Power'] = 0 - random_row['Power'].values[0]
#         hourTemp =  row['timestamp'].hour
#         if hourTemp>=0 and hourTemp < 12:
#             # gap = (row['timestamp'] - row['timestamp'].dt.normalize()).total_seconds() // 60
#             # print(gap)
#             df.at[index,'Power'] = 0 -df.at[index+390,'Power']
#         if hourTemp>12 and hourTemp<24:
#             df.at[index,'Power'] = 0 -df.at[index-359,'Power']
# df.to_csv("new_pv_data.csv")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取数据
file_path = '../data/pv_data.csv'
data = pd.read_csv(file_path)

# 找到 Power 列中为 0 的索引
zero_indices = data[data['Power'] == 0].index

# 提取非零值并计算其相反数
negative_values = -data[data['Power'] != 0]['Power'].values

# 用负值循环填充 0 值位置
negative_filled = np.resize(negative_values, len(zero_indices))
data.loc[zero_indices, 'Power'] = negative_filled

# 保存修改后的数据到新的 CSV 文件
output_file_path = 'data/symmetric_power_data_02.csv'
data.to_csv(output_file_path, index=False)
print(f"填充后的数据已保存到 {output_file_path}")

# 画折线图
plt.figure(figsize=(12, 6))
plt.plot(data['timestamp'], data['Power'], label='Power', linewidth=1)
plt.title('Symmetric Power Data')
plt.xlabel('Timestamp')
plt.ylabel('Power')
plt.xticks([])  # 隐藏 x 轴标签以优化密集数据的显示
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
