import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取数据
file_path = 'data/symmetric_power_data_01_small.csv'
data = pd.read_csv(file_path)


# 画折线图
plt.figure(figsize=(12, 6))
plt.plot(data['timestamp'], data['Power'], label='Power', linewidth=1)
plt.title('Raw Power Data')
plt.xlabel('Timestamp')
plt.ylabel('Power')
plt.xticks([])  # 隐藏 x 轴标签以优化密集数据的显示
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig('pv_data.png')
plt.show()
