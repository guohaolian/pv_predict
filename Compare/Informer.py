import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

# 全局参数管理
CONFIG = {
    "input_dim": 10,  # 输入特征维度 (包含原始特征和额外时间特征)
    "hidden_dim": 256,  # 隐藏层维度（256）
    "output_dim": 120,  # 输出维度（预测未来4小时，即240分钟）
    "num_layers": 3,  # LSTM层数
    "learning_rate": 0.0003,  # 初始学习率
    "batch_size": 64,  # 批量大小
    "num_epochs": 800,  # 训练轮数
    "seed": 42,  # 随机种子
    "test_size": 0.3  # 测试集比例
}

# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 数据预处理函数，包含时间特征和标签标准化
def load_data():
    # 读取数据
    weather_data = pd.read_csv('../data/weather_data_01.csv', parse_dates=['timestamp'])
    pv_data = pd.read_csv('../data/pv_data.csv', parse_dates=['timestamp'])

    # 合并数据，并将 timestamp 设置为 DatetimeIndex
    data = pd.merge_asof(weather_data.sort_values('timestamp'),
                         pv_data.sort_values('timestamp'),
                         on='timestamp')
    data.set_index('timestamp', inplace=True)

    # 确保 index 是 DatetimeIndex 类型
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)

    # 添加时间特征
    data['hour_of_day'] = data.index.hour
    data['day_of_week'] = data.index.dayofweek


    # 仅去除超过 99% 分位数的异常值
    # data = data[data['Power'] < data['Power'].quantile(0.99)]

    return data


def preprocess_data(data, input_length=120, pred_length=120):
    scaler = StandardScaler()
    features = data.drop(columns=['Power'])
    labels = data[['Power']]

    features_scaled = scaler.fit_transform(features)
    labels_scaled = scaler.fit_transform(labels)

    data_scaled = np.hstack((features_scaled, labels_scaled))

    X, y = [], []
    for i in range(len(data) - input_length - pred_length):
        X.append(data_scaled[i:i + input_length, :-1])
        y.append(data_scaled[i + input_length:i + input_length + pred_length, -1])

    X, y = np.array(X), np.array(y)

    # 数据集划分
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=CONFIG["test_size"],
                                                        random_state=CONFIG["seed"])
    return X_train, X_test, y_train, y_test, scaler


# Informer 模型定义，加入 Dropout
class Informer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout=0.3):
        super(Informer, self).__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        decoder_output, _ = self.decoder(hidden)
        output = self.fc(decoder_output[-1])
        return output


# 训练和预测模块
def train_model(model, train_loader, criterion, optimizer, scheduler, num_epochs=CONFIG["num_epochs"]):
    model.to(device)
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step(epoch_loss)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss / len(train_loader):.4f}")
    return model


def predict_model(model, test_loader, scaler):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch)
            predictions.append(y_pred.cpu().numpy())
            targets.append(y_batch.numpy())

    # 反标准化并裁剪负值
    predictions = scaler.inverse_transform(np.concatenate(predictions))
    targets = scaler.inverse_transform(np.concatenate(targets))

    # 将负值裁剪为 0
    predictions = np.clip(predictions, a_min=0, a_max=None)
    targets = np.clip(targets, a_min=0, a_max=None)

    return predictions, targets



def evaluate_metrics(predictions, targets):
    # 计算 MAE
    mae = mean_absolute_error(targets, predictions)
    # 计算 MSE
    mse = mean_squared_error(targets, predictions)
    # 计算 RMSE
    rmse = np.sqrt(mse)
    # 计算 R-squared
    r2 = r2_score(targets, predictions)

    return mae, mse, rmse, r2
def save_metrics_to_file(mae, mse, rmse, r2, file_path="results/metrics.txt"):
    with open(file_path, "w") as file:
        file.write(f"MAE: {mae:.4f}\n")
        file.write(f"MSE: {mse:.4f}\n")
        file.write(f"RMSE: {rmse:.4f}\n")
        file.write(f"R-squared: {r2:.4f}\n")

# 修改后的 main 函数
def main():
    # 设置随机种子和加载配置
    set_seed(CONFIG["seed"])

    # 加载和处理数据
    data = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(data)

    # 数据集和数据加载器
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    # 初始化模型、损失函数、优化器和学习率调度器
    model = Informer(input_dim=CONFIG["input_dim"], hidden_dim=CONFIG["hidden_dim"],
                     output_dim=CONFIG["output_dim"], num_layers=CONFIG["num_layers"])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    # 训练模型
    model = train_model(model, train_loader, criterion, optimizer, scheduler)

    # 在测试集上预测未来4小时
    predictions, targets = predict_model(model, test_loader, scaler)

    # 保存预测结果
    results = pd.DataFrame({'Predictions': predictions.flatten(), 'Actual': targets.flatten()})
    results.to_csv('results/predictions.csv', index=False)
    print("Predictions saved to 'results/predictions.csv'.")

    # 计算并打印评价指标
    mae, mse, rmse, r2 = evaluate_metrics(predictions.flatten(), targets.flatten())
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R-squared: {r2:.4f}")
    save_metrics_to_file(mae, mse, rmse, r2)

    return predictions, targets


# 结果可视化
# 结果可视化
import matplotlib.pyplot as plt

def plot_predictions(predictions, targets, display_hours=2):
    display_points = display_hours * 60  # 显示最后4小时的点数

    plt.figure(figsize=(24, 6))

    # 绘制图表
    plt.plot(targets[-display_points:], color='blue', label="Actual Power")
    plt.plot(predictions[-display_points:], color='orange', label="Predicted Power")

    plt.xlabel("Time (last 2 hours)")
    plt.ylabel("Power (kW)")
    plt.title("Actual vs Predicted Power (Last 2 Hours)")

    # 获取当前的句柄和标签，移除重复项
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc="upper right")

    # 保存和显示图形
    plt.savefig("results/predictions_last_2_hours.png")
    plt.show()




if __name__ == "__main__":
    # 运行主程序
    predictions, targets = main()
    plot_predictions(predictions, targets, display_hours=2)
    print("Visualization saved to 'results/predictions_last_2_hours.png'")