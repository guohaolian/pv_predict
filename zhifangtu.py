import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV 文件
data = pd.read_csv('result3/predictions01.csv')

# 绘制直方图
plt.figure(figsize=(10, 6))
plt.hist(data['Predictions'], bins=30, color='blue', alpha=0.7)
plt.title('Histogram of Power')
plt.xlabel('Power')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.75)

plt.show()
