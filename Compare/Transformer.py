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
import math


# 设置随机种子
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


# 全局参数管理
CONFIG = {
    "input_dim": 10,      # 输入特征维度 (包含原始特征和额外时间特征)
    "hidden_dim": 256,    # Transformer d_model
    "output_dim": 120,    # 输出维度（预测未来4小时，即240分钟；此处保持原代码）
    "num_layers": 3,      # Transformer Encoder 层数
    "learning_rate": 0.0003,
    "batch_size": 64,
    "num_epochs": 800,
    "seed": 42,
    "test_size": 0.3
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

    # 仅去除超过 99% 分位数的异常值（保持原代码注释状态）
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
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG["test_size"], random_state=CONFIG["seed"]
    )
    return X_train, X_test, y_train, y_test, scaler


# -------------------------
# Transformer 模型定义
# -------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.3, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [B, T, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerModel(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers,
        dropout=0.3,
        nhead=8
    ):
        super().__init__()
        d_model = hidden_dim
        if d_model % nhead != 0:
            raise ValueError(f"hidden_dim (d_model={d_model}) 必须能被 nhead={nhead} 整除")

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, dropout=dropout, max_len=10000)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,   # 输入/输出 [B, T, C]
            activation="gelu",
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x):
        # x: [B, T, input_dim]
        x = self.input_proj(x)      # [B, T, d_model]
        x = self.pos_encoder(x)     # [B, T, d_model]
        enc = self.encoder(x)       # [B, T, d_model]
        last = enc[:, -1, :]        # [B, d_model]
        out = self.fc(last)         # [B, output_dim]
        return out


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
    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)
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

    # 初始化模型、损失函数、优化器和学习率调度器（仅这里替换为 TransformerModel）
    model = TransformerModel(
        input_dim=CONFIG["input_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        output_dim=CONFIG["output_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=0.3,
        nhead=8
    )
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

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
def plot_predictions(predictions, targets, display_hours=2):
    display_points = display_hours * 60  # 显示最后2小时的点数（保持原逻辑）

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
