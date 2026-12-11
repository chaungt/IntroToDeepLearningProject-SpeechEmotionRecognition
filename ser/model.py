import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualCNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.15):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)
        self.pool = nn.MaxPool2d(kernel_size=(2, 2))

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.activation(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.activation(out + identity)
        out = self.dropout(out)
        out = self.pool(out)
        return out


class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        # x: [batch, time, features]
        weights = torch.softmax(self.score(x), dim=1)
        context = torch.sum(x * weights, dim=1)
        return context, weights


class SERModel(nn.Module):
    def __init__(self, in_channels=4, num_classes=8, lstm_hidden=128, freq_bands=4, dropout=0.4):
        super().__init__()
        self.freq_bands = freq_bands
        self.cnn = nn.Sequential(
            ResidualCNNBlock(in_channels, 32, dropout=0.10),
            ResidualCNNBlock(32, 64, dropout=0.15),
            ResidualCNNBlock(64, 128, dropout=0.20),
        )
        lstm_input_dim = 128 * freq_bands
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        rnn_out_dim = lstm_hidden * 2
        self.attention = Attention(rnn_out_dim)
        # Concatenates attention pooling + temporal mean pooling -> rnn_out_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(rnn_out_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: [batch, channels, freq, time]
        x = self.cnn(x)
        x = F.adaptive_avg_pool2d(x, (self.freq_bands, x.shape[-1]))
        # [batch, channels, freq_bands, time] -> [batch, time, channels * freq_bands]
        batch, channels, freq_bands, time_steps = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(batch, time_steps, channels * freq_bands)

        lstm_out, _ = self.lstm(x)
        attn_context, _ = self.attention(lstm_out)
        mean_context = lstm_out.mean(dim=1)
        features = torch.cat([attn_context, mean_context], dim=-1)
        return self.classifier(features)
