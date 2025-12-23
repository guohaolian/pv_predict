import pandas as pd

# 读取 CSV 文件
data = pd.read_csv('data/resampled_weather_data.csv', parse_dates=['timestamp'], index_col='timestamp')

# 进行重采样，1小时重采样到1分钟并进行线性插值
resampled_data = data.resample('T').interpolate(method='linear')

# 向前填充空白数据
resampled_data.fillna(method='ffill', inplace=True)

# 格式化 timestamp，去掉秒部分
resampled_data.index = resampled_data.index.floor('T')

# 保存重采样后的数据到新的 CSV 文件
resampled_data.to_csv('data/weather_data.csv')
