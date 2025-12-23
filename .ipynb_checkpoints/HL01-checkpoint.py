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
# 全局参数管理
#小数据集：12，256，240，0.0003，128，700，45，0.3
CONFIG = {
    "input_dim": 12,  # 输入特征维度 (包含原始特征和额外时间特征)
    "hidden_dim": 256,  # 隐藏层维度
    "output_dim": 240,  # 输出维度（预测未来4小时，即240分钟）
    "learning_rate": 0.0003,  # 初始学习率
    "batch_size": 128,  # 批量大小
    "num_epochs": 700,  # 训练轮数
    "seed": 45,  # 随机种子
    "test_size": 0.3  # 测试集比例
}


# 设置随机种子
def set_seed(seed=CONFIG["seed"]):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)



# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 数据预处理函数，包含时间特征和标签标准化
def load_data():
    # 合并数据，并将 timestamp 设置为 DatetimeIndex
    data = pd.read_csv('data/combined_data_01.csv', parse_dates=['timestamp'])
    data.set_index('timestamp', inplace=True)
    # print(data.shape)
    # 确保 index 是 DatetimeIndex 类型
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)

    # 添加时间特征
    data['hour_of_day'] = data.index.hour
    data['day_of_week'] = data.index.dayofweek
    data['Power_diff'] = data['Power'].diff().fillna(0)
    data['Power_mean'] = data['Power'].rolling(window=5, min_periods=1).mean()
    # print(data['Power_diff'].shape)
    # print(data['Power_mean'].shape)
    # 异常值处理
    # data = data[(data['Power'] > 0) & (data['Power'] < data['Power'].quantile(0.99))]

    return data


def preprocess_data(data, input_length=240, pred_length=240):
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


import torch
import torch.nn as nn


class FusionNetwork(nn.Module):
    def __init__(self, input_dim):
        super(FusionNetwork, self).__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x1, x2):
        # 将 y_pred1 和 y_pred2 合并为一个张量
        combined_input = torch.cat((x1, x2), dim=-1)
        y_pred = self.fc(combined_input)
        return y_pred


class DualEncoderModel(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_encoder_layers, dim_feedforward, dropout):
        super(DualEncoderModel, self).__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

        self.embedding = nn.Linear(input_dim, d_model)
        # Encoder 1
        self.encoder1 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                                   dropout=dropout)
        self.transformer_encoder1 = nn.TransformerEncoder(self.encoder1, num_layers=num_encoder_layers)

        # Encoder 2
        self.encoder2 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                                   dropout=dropout)
        self.transformer_encoder2 = nn.TransformerEncoder(self.encoder2, num_layers=num_encoder_layers)

        # Output layers
        self.fc_out1 = nn.Linear(d_model, 1)  # Output for loss1
        self.fc_out2 = nn.Linear(d_model, 1)  # Output for loss2
        self.fusion_network = FusionNetwork(2)

    def forward(self, src):
        # Forward pass for Encoder 1
        src1 = src.clone()
        src1 = self.embedding(src1)
        src1 = src1.permute(1, 0, 2)  # Transformer expects (seq_len, batch, feature)
        output1 = self.transformer_encoder1(src1)
        output1 = output1.permute(1, 0, 2)  # Back to (batch, seq_len, feature)

        # Forward pass for Encoder 2
        src2 = src.clone()
        src2 = self.embedding(src2)
        src2 = src2.permute(1, 0, 2)  # Transformer expects (seq_len, batch, feature)
        output2 = self.transformer_encoder2(src2)
        output2 = output2.permute(1, 0, 2)  # Back to (batch, seq_len, feature)

        # Get outputs for loss1 and loss2
        y_pred1 = self.fc_out1(output1)  # Assuming we only care about the last time step
        y_pred2 = self.fc_out2(output2)  # Assuming we only care about the last time step
        # Fuse the outputs
        y_pred = self.fusion_network(y_pred1, y_pred2)
        return y_pred.squeeze(-1)  #y_pred1,y_pred2


import torch
import torch.nn as nn


class CustomLoss1(nn.Module):
    def __init__(self):
        super(CustomLoss1, self).__init__()

    def forward(self, y_pred, y_true):
        # Define your custom loss calculation here
        return ((y_pred - y_true) ** 2).mean()


class CustomLoss2(nn.Module):
    def __init__(self):
        super(CustomLoss2, self).__init__()

    def forward(self, y_pred, y_true):
        # Define your custom loss calculation here
        return torch.abs(y_pred - y_true).mean()


def train_model(model, train_loader, criterion, optimizer1, optimizer2, optimizer, scheduler1, scheduler2,
                num_epochs=CONFIG["num_epochs"]):
    model.to(device)
    model.train()
    loss1 = CustomLoss1()
    loss2 = CustomLoss2()
    for epoch in range(num_epochs):
        epoch_loss1 = 0
        epoch_loss2 = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            # optimizer1.zero_grad()
            # optimizer2.zero_grad()
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss1_val = loss1(y_pred, y_batch)
            loss2_val = loss2(y_pred, y_batch)
            loss1_val.backward(retain_graph=True)  # Backward pass for loss1
            # optimizer1.step()
            loss2_val.backward()  # Backward pass for loss2
            optimizer.step()

            epoch_loss1 += loss1_val.item()
            epoch_loss2 += loss2_val.item()
            epoch_loss = (epoch_loss1 + epoch_loss2) / 2
        # scheduler1.step(epoch_loss1)
        # scheduler2.step(epoch_loss2)
        # if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss / len(train_loader):.4f},Loss1: {epoch_loss1 / len(train_loader):.4f}, Loss2: {epoch_loss2 / len(train_loader):.4f}")
    return model


def predict_model(model, test_loader, scaler):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch)

            # y_pred = model(X_batch)
            # print(X_batch.shape)#[32,240,12]
            # print(y_pred.shape)#[32,240]
            # y_pred = (y_pred1+y_pred2)/2
            y_batch = y_batch.numpy()
            y_pred_re = y_pred.cpu().numpy()

            y_pred_re[y_batch == 0] = 0
            predictions.append(y_pred_re)
            # y_batch_c[y_batch_c <= 0] = 0
            # print(len(predictions))
            # print(len(predictions[0]))#32
            targets.append(y_batch)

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
def save_metrics_to_file(mae, mse, rmse, r2, file_path="result3/metrics2.txt"):
    with open(file_path, "w") as file:
        file.write(f"MAE: {mae:.4f}\n")
        file.write(f"MSE: {mse:.4f}\n")
        file.write(f"RMSE: {rmse:.4f}\n")
        file.write(f"R-squared: {r2:.4f}\n")

def plot_predictions(predictions, targets, display_hours=4):
    display_points = display_hours * 60

    plt.figure(figsize=(24, 6))

    # 绘制图表
    plt.plot(targets[-display_points:], color='blue', label="Actual Power")
    plt.plot(predictions[-display_points:], color='orange', label="Predicted Power")

    plt.xlabel("Time (last 4 hours)")
    plt.ylabel("Power (kW)")
    plt.title("Actual vs Predicted Power (Last 4 Hours)")

    # 获取当前的句柄和标签，移除重复项
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc="upper right")

    # 保存和显示图形
    plt.savefig("result3/predictions_plot_02.png")
    plt.show()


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
    #小数据集：12,256,8,6,1024,0.5
    input_dim = 12
    d_model = 256
    nhead = 8
    num_encoder_layers = 6
    dim_feedforward = 1024
    dropout = 0.5

    # model = TransformerModel(input_dim, d_model, nhead, num_encoder_layers, dim_feedforward, dropout)

    model = DualEncoderModel(input_dim, d_model, nhead, num_encoder_layers, dim_feedforward, dropout)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0003)
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    optimizer1 = optim.Adam(model.encoder1.parameters(), lr=0.001)
    optimizer2 = optim.Adam(model.encoder2.parameters(), lr=0.001)
    scheduler1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer1, mode='min', factor=0.5, patience=10)
    scheduler2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer2, mode='min', factor=0.5, patience=10)

    model = train_model(model, train_loader, criterion, optimizer1, optimizer2, optimizer, scheduler1, scheduler2)
    # 训练模型
    # model = train_model(model, train_loader, criterion, optimizer, scheduler)

    # 在测试集上预测未来4小时
    predictions, targets = predict_model(model, test_loader, scaler)
    # print(predictions.shape)
    # print(targets.shape)

    # 保存预测结果
    results = pd.DataFrame({'Predictions': predictions.flatten(), 'Actual': targets.flatten()})
    results.to_csv('result3/predictions02.csv', index=False)
    print("Predictions saved to 'predictions.csv'.")

    # 计算并打印评价指标
    mae, mse, rmse, r2 = evaluate_metrics(predictions.flatten(), targets.flatten())
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
    save_metrics_to_file(mae, mse, rmse, r2)

    # 可视化最后4小时的预测并保存图片
    plot_predictions(predictions, targets)


if __name__ == "__main__":
    main()