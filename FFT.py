# import numpy as np
# import matplotlib.pyplot as plt
#
# import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
#
# # 读取数据
# data = np.genfromtxt('data/pv_data.csv', delimiter=',', skip_header=1)
#
# # 提取时间戳和功率数据
# timestamps = data[:, 0]
# power = data[:, 1]
#
# # 对功率数据进行傅里叶变换
# fft_power = np.fft.fft(power)
#
# # 计算频率
# n = len(power)
# T = 1.0 / 60.0  # 假设数据每隔1分钟采集一次
# freq = np.fft.fftfreq(n, d=T)
#
# # 只取正频率部分
# positive_freq = freq[:n//2]
# positive_fft_power = np.abs(fft_power[:n//2])
#
# # 绘制结果
# plt.figure(figsize=(12, 6))
# plt.plot(positive_freq, positive_fft_power)
# plt.title('傅里叶变换结果')
# plt.xlabel('频率 (Hz)')
# plt.ylabel('功率谱密度')
# plt.grid(True)
# plt.savefig('pv_data_FFT.png')
# plt.show()


# import numpy as np
# import matplotlib.pyplot as plt
#
# # 设置中文字体为黑体
# plt.rcParams['font.sans-serif'] = ['SimHei']
# # 解决负号显示问题
# plt.rcParams['axes.unicode_minus'] = False
#
# # 读取数据
# data = np.genfromtxt('data/symmetric_power_data_01.csv', delimiter=',', skip_header=1)
#
# # 提取时间戳和功率数据
# timestamps = data[:, 0]
# power = data[:, 1]
#
# # 对功率数据进行傅里叶变换
# fft_power = np.fft.fft(power)
#
# # 计算频率
# n = len(power)
# T = 1.0 / 60.0  # 假设数据每隔1分钟采集一次
# freq = np.fft.fftfreq(n, d=T)
#
# # 只取正频率部分
# positive_freq = freq[:n//2]
# positive_fft_power = np.abs(fft_power[:n//2])
#
# # 设置横坐标刻度间隔
# x_ticks = np.arange(0, max(positive_freq), 2.0)  # 你可以根据需要调整这里的0.5为其他的间隔值
#
# # 绘制结果
# plt.figure(figsize=(12, 6))
# plt.plot(positive_freq, positive_fft_power)
# plt.title('傅里叶变换结果')
# plt.xlabel('频率 (Hz)')
# plt.ylabel('功率谱密度')
# plt.grid(True)
# plt.xticks(x_ticks)  # 设置横坐标刻度
# plt.xlim(0,2)
# plt.savefig('symmetric_power_data_01_big_FFT.png')
# plt.show()


# import numpy as np
# import matplotlib.pyplot as plt
#
# # 设置中文字体为黑体并解决负号显示问题
# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False
#
# # 读取第一个数据集
# data1 = np.genfromtxt('data/pv_data.csv', delimiter=',', skip_header=1)
#
# # 提取第一个数据集的时间戳和功率数据
# timestamps1 = data1[:, 0]
# power1 = data1[:, 1]
#
# # 对第一个数据集的功率数据进行傅里叶变换
# fft_power1 = np.fft.fft(power1)
#
# # 计算第一个数据集的频率
# n1 = len(power1)
# T1 = 1.0 / 60.0  # 假设数据每隔1分钟采集一次
# freq1 = np.fft.fftfreq(n1, d=T1)
#
# # 只取第一个数据集的正频率部分
# positive_freq1 = freq1[:n1//2]
# positive_fft_power1 = np.abs(fft_power1[:n1//2])
#
# # 读取第二个数据集
# data2 = np.genfromtxt('data/symmetric_power_data_01.csv', delimiter=',', skip_header=1)
#
# # 提取第二个数据集的时间戳和功率数据
# timestamps2 = data2[:, 0]
# power2 = data2[:, 1]
#
# # 对第二个数据集的功率数据进行傅里叶变换
# fft_power2 = np.fft.fft(power2)
#
# # 计算第二个数据集的频率
# n2 = len(power2)
# T2 = 1.0 / 60.0  # 假设数据每隔1分钟采集一次
# freq2 = np.fft.fftfreq(n2, d=T2)
#
# # 只取第二个数据集的正频率部分
# positive_freq2 = freq2[:n2//2]
# positive_fft_power2 = np.abs(fft_power2[:n2//2])
#
# # 绘制结果
# plt.figure(figsize=(12, 6))
# plt.plot(positive_freq2, positive_fft_power2,color='orange', label='对称功率数据')
# plt.plot(positive_freq1, positive_fft_power1, color='blue',alpha=0.4,label='原始功率数据')
# plt.title('傅里叶变换结果')
# plt.xlabel('频率 (Hz)')
# plt.ylabel('功率谱密度')
# plt.legend()
# plt.grid(True)
# plt.savefig('combined_FFT.png')
# plt.show()


import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体为黑体
plt.rcParams['font.sans-serif'] = ['SimHei']
# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False

# 读取第一个数据集
data1 = np.genfromtxt('data/pv_data.csv', delimiter=',', skip_header=1)

# 提取第一个数据集的时间戳和功率数据
timestamps1 = data1[:, 0]
power1 = data1[:, 1]

# 对第一个数据集的功率数据进行傅里叶变换
fft_power1 = np.fft.fft(power1)

# 计算第一个数据集的频率
n1 = len(power1)
T1 = 1.0 / 60.0  # 假设数据每隔1分钟采集一次
freq1 = np.fft.fftfreq(n1, d=T1)

# 只取第一个数据集的正频率部分
positive_freq1 = freq1[:n1//2]
positive_fft_power1 = np.abs(fft_power1[:n1//2])

# 读取第二个数据集
data2 = np.genfromtxt('data/symmetric_power_data_01.csv', delimiter=',', skip_header=1)

# 提取第二个数据集的时间戳和功率数据
timestamps2 = data2[:, 0]
power2 = data2[:, 1]

# 对第二个数据集的功率数据进行傅里叶变换
fft_power2 = np.fft.fft(power2)

# 计算第二个数据集的频率
n2 = len(power2)
T2 = 1.0 / 60.0  # 假设数据每隔1分钟采集一次
freq2 = np.fft.fftfreq(n2, d=T2)

# 只取第二个数据集的正频率部分
positive_freq2 = freq2[:n2//2]
positive_fft_power2 = np.abs(fft_power2[:n2//2])

# 设置横坐标刻度间隔
x_ticks = np.arange(0, max(max(positive_freq1), max(positive_freq2)), 2.0)  # 根据两个数据集的最大频率设置

# 绘制结果
plt.figure(figsize=(12, 6))
plt.plot(positive_freq2, positive_fft_power2, color='orange', label='对称功率数据')
plt.plot(positive_freq1, positive_fft_power1, color='blue', alpha=0.4, label='原始功率数据')
plt.title('傅里叶变换结果')
plt.xlabel('频率 (Hz)')
plt.ylabel('功率谱密度')
plt.legend()
plt.grid(True)
plt.xticks(x_ticks)  # 设置横坐标刻度
plt.xlim(0, 2)
plt.savefig('combined_big_FFT.png')
plt.show()
