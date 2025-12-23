import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 全局参数管理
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
    data = pd.read_csv('../data/combined_data_01.csv', parse_dates=['timestamp'])
    data.set_index('timestamp', inplace=True)
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)

    # 添加时间特征
    data['hour_of_day'] = data.index.hour
    data['day_of_week'] = data.index.dayofweek
    data['Power_diff'] = data['Power'].diff().fillna(0)
    data['Power_mean'] = data['Power'].rolling(window=5, min_periods=1).mean()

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


class FusionNetwork(nn.Module):
    def __init__(self, input_dim, model_dim, num_heads, num_layers, quantiles=(0.05, 0.5, 0.95)):
        super(FusionNetwork, self).__init__()
        self.quantiles = quantiles
        self.fc = nn.Linear(input_dim * 2, model_dim)
        self.transformer = nn.Transformer(
            d_model=model_dim,
            nhead=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers
        )
        # 输出 num_quantiles 个值
        self.fc_out = nn.Linear(model_dim, len(quantiles))

    def forward(self, x1, x2):
        """
        x1, x2: [batch, seq_len, input_dim]
        返回: [batch, seq_len, num_quantiles] 或者 [batch, pred_len, num_quantiles]
        这里示例简单起见，仍然取最后一个时间步的特征
        """
        combined_input = torch.cat((x1, x2), dim=-1)           # [B, T, 2*input_dim]
        embedded_input = self.fc(combined_input)               # [B, T, d_model]

        # nn.Transformer 默认输入 [T, B, d_model]
        src = tgt = embedded_input.permute(1, 0, 2)            # [T, B, d_model]
        transformed_output = self.transformer(src, tgt)        # [T, B, d_model]

        # 取最后一个时间步
        last_step = transformed_output[-1]                     # [B, d_model]
        y_pred = self.fc_out(last_step)                        # [B, num_quantiles]

        # 如果你希望有 240 个时间步的输出，可以根据自己的序列建模方式改这里
        # 例如直接对所有时间步做 fc_out 得到 [T, B, num_quantiles] 再 permute
        return y_pred  # [B, num_quantiles]


def train_fusion_network(model, train_loader, optimizer, num_epochs, device, quantiles=(0.05, 0.5, 0.95)):
    model.to(device)
    model.train()
    criterion = QuantileLoss(quantiles)

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for x1, x2, y in train_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)   # y: [B, pred_len]（或 [B]）

            optimizer.zero_grad()
            y_pred = model(x1, x2)                                   # [B, num_quantiles] 或 [B, pred_len, num_quantiles]

            # 如果 y 是 [B] 而 y_pred 是 [B, num_quantiles]，要扩一维：
            if y.dim() == 1:
                y = y.unsqueeze(-1)                                  # [B, 1]

            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss/len(train_loader):.4f}')


class TimeSeriesResNet(nn.Module):
    def __init__(self, input_dim, d_model):
        super(TimeSeriesResNet, self).__init__()

        # 创建 ResNet50 模型实例，不使用预训练权重
        self.embedding = models.resnet50(pretrained=False)
        # 修改第一层以接受 1D 输入
        self.embedding.conv1 = nn.Conv1d(input_dim, 128, kernel_size=7, stride=2, padding=3, bias=False)
        # 修改最后一层以输出 d_model 特征
        self.embedding.fc = nn.Linear(self.embedding.fc.in_features, d_model)

    def forward(self, x1):
        embeddingx1 = self.embedding(x1)
        return embeddingx1

def train_resnet_model(model, train_loader, criterion, optimizer, num_epochs, device):
    model.to(device)
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for x1, x2, y in train_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            optimizer.zero_grad()
            y_pred = model(x1, x2)
            loss = CustomLoss3(y_pred, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f'Epoch {epoch+1}/{num_epochs}, Loss_embedding: {epoch_loss/len(train_loader)}')

class DualEncoderModel(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout):
        super(DualEncoderModel, self).__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

        # Embedding layers for both encoders
        self.embedding = TimeSeriesResNet(input_dim, d_model)


        # Encoder 1
        encoder_layer1 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_encoder1 = nn.TransformerEncoder(encoder_layer1, num_layers=num_encoder_layers)

        # Encoder 2
        encoder_layer2 = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_encoder2 = nn.TransformerEncoder(encoder_layer2, num_layers=num_encoder_layers)

        # Decoder 1
        decoder_layer1 = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_decoder1 = nn.TransformerDecoder(decoder_layer1, num_layers=num_decoder_layers)

        # Decoder 2
        decoder_layer2 = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_decoder2 = nn.TransformerDecoder(decoder_layer2, num_layers=num_decoder_layers)

        # Output layers for both decoders
        self.fc_out1 = nn.Linear(d_model, 1)  # Output for loss1
        self.fc_out2 = nn.Linear(d_model, 1)  # Output for loss2

    def forward(self, src, tgt):
        # For encoder 1
        src1 = self.embedding(src)
        src1 = src1.permute(1, 0, 2)  # Transformer expects (seq_len, batch, feature)
        memory1 = self.transformer_encoder1(src1)
        memory1 = memory1.permute(1, 0, 2)

        # For encoder 2
        src2 = self.embedding(src)
        src2 = src2.permute(1, 0, 2)
        memory2 = self.transformer_encoder2(src2)
        memory2 = memory2.permute(1, 0, 2)

        # For decoder 1
        tgt1 = tgt.clone()
        tgt1 = self.embedding(tgt1)  # Assuming the same embedding for decoder input as encoder input
        tgt1 = tgt1.permute(1, 0, 2)
        output1 = self.transformer_decoder1(tgt1, memory1)
        output1 = output1.permute(1, 0, 2)
        y_pred1 = self.fc_out1(output1)

        # For decoder 2
        tgt2 = tgt.clone()
        tgt2 = self.embedding(tgt2)  # Assuming the same embedding for decoder input as encoder input
        tgt2 = tgt2.permute(1, 0, 2)
        output2 = self.transformer_decoder2(tgt2, memory2)
        output2 = output2.permute(1, 0, 2)
        y_pred2 = self.fc_out2(output2)

        return memory1, memory2, y_pred1.squeeze(-1), y_pred2.squeeze(-1)

    def predict_with_uncertainty(self, src, n_iter=120):
        self.train()  # Enable dropout during inference
        predictions = []
        for _ in range(n_iter):
            y_pred = self(src)
            predictions.append(y_pred.unsqueeze(0))
        predictions = torch.cat(predictions, dim=0)
        mean_prediction = predictions.mean(dim=0)
        std_prediction = predictions.std(dim=0)
        return mean_prediction, std_prediction

class QuantileLoss(nn.Module):
    def __init__(self, quantiles):
        """
        quantiles: list or tuple, e.g. [0.05, 0.5, 0.95]
        """
        super().__init__()
        self.quantiles = quantiles

    def forward(self, y_pred, y_true):
        """
        y_pred: [batch, pred_len, num_quantiles]
        y_true: [batch, pred_len]
        """
        losses = []
        for i, q in enumerate(self.quantiles):
            # 取出当前分位数的预测
            y_q = y_pred[..., i]
            e = y_true - y_q    # 注意是真实 - 预测
            # pinball loss
            loss_q = torch.maximum((q - 1) * e, q * e).mean()
            losses.append(loss_q)
        return sum(losses) / len(losses)

class CustomLoss1(nn.Module):
    def __init__(self):
        super(CustomLoss1, self).__init__()

    def forward(self, y_pred, y_true):
        return ((y_pred - y_true) ** 2).mean()


class CustomLoss2(nn.Module):
    def __init__(self):
        super(CustomLoss2, self).__init__()

    def forward(self, y_pred, y_true):
        return torch.abs(y_pred - y_true).mean()

class CustomLoss3(nn.Module):
    def __init__(self):
        super(CustomLoss2, self).__init__()

    def forward(self, y_pred, y_true):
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
        for X_batch_1, y_batch_1,x_batch_2,y_batch_2 in train_loader:
            X_batch_1, y_batch_1 = X_batch_1.to(device), y_batch_1.to(device)
            X_batch_2, y_batch_2 = X_batch_2.to(device), y_batch_2.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred_1, y_pred_2 = model(X_batch_1, X_batch_2)
            loss1_val = loss1(y_pred_1, y_batch_1)
            loss2_val = loss2(y_pred_2, y_batch_2)
            loss1_val.backward(retain_graph=True)
            loss2_val.backward()
            optimizer.step()

            epoch_loss1 += loss1_val.item()
            epoch_loss2 += loss2_val.item()
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss1: {epoch_loss1 / len(train_loader):.4f}, Loss2: {epoch_loss2 / len(train_loader):.4f}")
    return model


def predict_model(model, test_loader, scaler, n_iter=120):
    model.eval()
    predictions, targets, std_predictions = [], [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.numpy()

            mean_pred, std_pred = model.predict_with_uncertainty(X_batch, n_iter=n_iter)

            mean_pred_re = mean_pred.cpu().numpy()
            std_pred_re = std_pred.cpu().numpy()

            predictions.append(mean_pred_re)
            std_predictions.append(std_pred_re)
            targets.append(y_batch)

    predictions = scaler.inverse_transform(np.concatenate(predictions))
    targets = scaler.inverse_transform(np.concatenate(targets))
    std_predictions = np.concatenate(std_predictions)

    predictions = np.clip(predictions, a_min=0, a_max=None)
    targets = np.clip(targets, a_min=0, a_max=None)

    return predictions, targets, std_predictions


def predict_model_qr(model, test_loader, scaler, device, quantiles=(0.05, 0.5, 0.95)):
    model.eval()
    preds_med, targets, lowers, uppers = [], [], [], []

    q_low, q_med, q_high = quantiles[0], quantiles[1], quantiles[2]

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            # 如果你的 FusionNetwork 需要 x1, x2 两个输入，需要对应拆开
            # 这里假设 DataLoader 里已经是 (x1, x2, y)，你可以按自己定义改
            X_batch = X_batch.to(device)
            y_np = y_batch.numpy()

            out = model(X_batch)         # 例如 [B, num_quantiles]
            out = out.cpu().numpy()

            # 根据你为 fc_out 排列的顺序取分位
            # 假设 out[..., 0]=q_low, out[..., 1]=q_med, out[..., 2]=q_high
            preds_med.append(out[..., 1])
            lowers.append(out[..., 0])
            uppers.append(out[..., 2])
            targets.append(y_np)

    preds_med = np.concatenate(preds_med)
    lowers = np.concatenate(lowers)
    uppers = np.concatenate(uppers)
    targets = np.concatenate(targets)

    # 反标准化（注意使用和标签一致的 scaler）
    preds_med = scaler.inverse_transform(preds_med.reshape(-1, 1)).flatten()
    lowers = scaler.inverse_transform(lowers.reshape(-1, 1)).flatten()
    uppers = scaler.inverse_transform(uppers.reshape(-1, 1)).flatten()
    targets = scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

    # 截断到非负
    preds_med = np.clip(preds_med, a_min=0, a_max=None)
    lowers = np.clip(lowers, a_min=0, a_max=None)
    uppers = np.clip(uppers, a_min=0, a_max=None)
    targets = np.clip(targets, a_min=0, a_max=None)

    return preds_med, targets, lowers, uppers
# ========================
# Bootstrap 区间相关
# ========================
def bootstrap_prediction_intervals(
    predictions,
    targets,
    n_bootstrap=1000,
    confidence_levels=[0.95, 0.90, 0.85]
):
    """
    基于残差的 Bootstrap 预测区间。
    predictions: 模型点预测, shape [N, T]
    targets: 真实值, shape [N, T]
    返回: {confidence: (lower[N, T], upper[N, T])}
    """
    pred_flat = predictions.flatten()
    targ_flat = targets.flatten()

    residuals = targ_flat - pred_flat
    n = len(pred_flat)

    # 存储 bootstrap 样本的“真实值轨迹”
    boot_samples = np.empty((n_bootstrap, n))

    for b in range(n_bootstrap):
        resampled_resid = np.random.choice(residuals, size=n, replace=True)
        boot_samples[b] = pred_flat + resampled_resid

    intervals = {}
    for conf in confidence_levels:
        alpha = 1.0 - conf
        lower_q = alpha / 2.0
        upper_q = 1.0 - alpha / 2.0

        lower = np.quantile(boot_samples, lower_q, axis=0)
        upper = np.quantile(boot_samples, upper_q, axis=0)

        intervals[conf] = (
            lower.reshape(predictions.shape),
            upper.reshape(predictions.shape)
        )

    return intervals
def evaluate_metrics(predictions, targets):
    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets, predictions)

    return mae, mse, rmse, r2

def calculate_picp_ace_qr(predictions, targets, lowers, uppers,confidence_levels=[0.95,0.90,0.85]):
    """
    这里假设只有一个固定置信度区间（例如 90%: 5%~95%）
    如果你要多个置信度，用多个分位数组合即可（例如 0.025/0.975）
    """
    # PICP: 真实值落在区间内的比例
    for confidence in confidence_levels:
        z_score = 1.96 if confidence == 0.95 else (1.645 if confidence == 0.90 else 1.44)
        picp = np.mean((targets >= lowers) & (targets <= uppers))
        # 1. 区间平均宽度 MPIW
        mpiW = np.mean(lowers - uppers)

        # 2. 归一化区间宽度 PINAW
        y_max = np.max(predictions)
        y_min = np.min(predictions)
        pinaw = mpiW / (y_max - y_min)

        # 超参数（可以按论文要求微调）
        gamma = 50.0
        eta = 50.0

        if picp >= z_score:
            cwc = pinaw
        else:
            cwc = pinaw * (1.0 + gamma * np.exp(-eta * (picp - z_score)))
    return picp, pinaw, cwc
def save_metrics_to_file(
    mae,
    mse,
    rmse,
    r2,
    picp_values,
    ace_values,
    confidence_levels=[0.95, 0.90, 0.85],
    file_path="result5/metrics_bootstrap.txt"
):
    with open(file_path, "w") as f:
        f.write(f"MAE: {mae:.4f}\n")
        f.write(f"MSE: {mse:.4f}\n")
        f.write(f"RMSE: {rmse:.4f}\n")
        f.write(f"R-squared: {r2:.4f}\n")
        for i, conf in enumerate(confidence_levels):
            f.write(f"{int(conf * 100)}% PICP: {picp_values[i]:.4f}\n")
            f.write(f"{int(conf * 100)}% 平均区间宽度(ACE): {ace_values[i]:.4f}\n")

def save_metrics_to_file(mae, mse, rmse, r2,picp_values,ace_values,confidence_levels=[0.95,0.90,0.85], file_path="result5/metricsv2.txt"):
    # 保存PICP和ACE指标到TXT文件
    with open(file_path, "w") as f:
        f.write(f"MAE: {mae:.4f}\n")
        f.write(f"MSE: {mse:.4f}\n")
        f.write(f"RMSE: {rmse:.4f}\n")
        f.write(f"R-squared: {r2:.4f}\n")
        for i, confidence in enumerate(confidence_levels):
            f.write(f"{int(confidence * 100)}% PICP: {picp_values[i]:.4f}\n")
            f.write(f"{int(confidence * 100)}% ACE: {ace_values[i]:.4f}\n")


def plot_predictions_with_uncertainty(predictions, targets, std_predictions, display_hours=4):
    display_points = display_hours * 60

    plt.figure(figsize=(24, 6))

    # # 确保 predictions 和 std_predictions 是一维的
    predictions = predictions.flatten()
    std_predictions = std_predictions.flatten()
    targets = targets.flatten()

    plt.plot(targets[-display_points:], color='blue', label="Actual Power")
    plt.plot(predictions[-display_points:], color='orange', label="Predicted Power")

    # 计算置信区间
    upper_bound = predictions + 2 * std_predictions
    lower_bound = predictions - 2 * std_predictions

    # 填充置信区间
    plt.fill_between(range(len(predictions[-display_points:])),
                     lower_bound[-display_points:], upper_bound[-display_points:], color='orange', alpha=0.3, label="95% Confidence Interval")

    plt.xlabel("Time (last 4 hours)")
    plt.ylabel("Power (kW)")
    plt.title("Actual vs Predicted Power with Uncertainty (Last 4 Hours)")

    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc="upper right")

    plt.savefig("result5/predictions_with_uncertainty_plotv2.png")
    plt.show()



def main():
    set_seed(CONFIG["seed"])

    # 加载数据并进行预处理
    data = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(data)

    # 创建数据加载器
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    # 初始化模型
    modelembedding = TimeSeriesResNet(CONFIG["input_dim"], CONFIG["hidden_dim"])
    model = DualEncoderModel(CONFIG["input_dim"], CONFIG["hidden_dim"], 8, 6, 1024, 0.5)
    optimizer = optim.Adam(model.parameters(), lr=0.0003)
    modelfusion = FusionNetwork(CONFIG["input_dim"], CONFIG["hidden_dim"],8, 6, 1024, 0.5)
    optimizer_fusion = optim.Adam(model.parameters(), lr=0.0003)
    # 训练模型
    modelembedding = train_resnet_model(modelembedding, train_loader, nn.MSELoss(), optimizer, CONFIG["num_epochs"], device)
    model = train_model(model, train_loader, nn.MSELoss(), optimizer, optimizer, optimizer, optimizer, optimizer)
    modelfusion = train_fusion_network(modelfusion, train_loader, nn.MSELoss(), optimizer_fusion, CONFIG["num_epochs"], device)

    # 在测试集上进行预测，获取预测值和区间
    predictions, targets = predict_model(modelfusion, test_loader, scaler, n_iter=120)

    # 6. Bootstrap 区间
    confidence_levels = [0.95, 0.90, 0.85]
    intervals = bootstrap_prediction_intervals(
        predictions,
        targets,
        n_bootstrap=1000,
        confidence_levels=confidence_levels
    )

    # 7. 保存不同置信度的预测区间
    for conf in confidence_levels:
        lower_bound, upper_bound = intervals[conf]
        results = pd.DataFrame({
            "Predictions": predictions.flatten(),
            "Actual": targets.flatten(),
            "Lower Bound": lower_bound.flatten(),
            "Upper Bound": upper_bound.flatten()
        })
        csv_path = f"result5/predictions_with_uncertainty_bootstrap_{int(conf * 100)}%.csv"
        results.to_csv(csv_path, index=False)
        print(f"Bootstrap predictions with {int(conf * 100)}% interval saved to '{csv_path}'.")
    # # 计算置信区间（95%）
    # upper_bound = predictions + 2 * std_predictions
    # lower_bound = predictions - 2 * std_predictions

    # 计算并打印评价指标
    mae, mse, rmse, r2 = evaluate_metrics(predictions.flatten(), targets.flatten())
    print(f"MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
    picp, pinaw, cwc = calculate_picp_ace_qr(predictions.flatten(), targets.flatten(), lower_bound.flatten(), upper_bound.flatten(), confidence_levels=[0.95,0.90,0.85])
    # 如果你想沿用原来的 save_metrics_to_file，可以伪装成只存 95% 一个置信度：
    save_metrics_to_file(mae, mse, rmse, r2, [picp], [pinaw], [cwc], confidence_levels=[0.95],
                         file_path="result5/metrics_kde.txt")
    picp_values, ace_values = calculate_picp_ace_qr(
        predictions,
        targets,
        intervals,
        confidence_levels=confidence_levels
    )
    save_metrics_to_file(mae, mse, rmse, r2,picp_values, ace_values, confidence_levels)
    print("Metrics saved to 'metrics.txt'.")

    # 可视化带有不确定性的预测
    plot_predictions_with_uncertainty(predictions, targets)



if __name__ == "__main__":
    main()
