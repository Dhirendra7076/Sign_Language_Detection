
import math

import torch
import torch.nn as nn

from features import FEATURE_DIM, SEQUENCE_LENGTH


# ==================================================
# MODEL 1: LSTM
# ==================================================

class LSTMClassifier(nn.Module):

    def __init__(
        self,
        input_dim=FEATURE_DIM,
        hidden_dim=64,
        num_layers=2,
        num_classes=8,
        dropout=0.3
    ):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):

        x = self.projection(x)

        output, (hidden, cell) = self.lstm(x)

        final_hidden = hidden[-1]

        logits = self.classifier(final_hidden)

        return logits


# ==================================================
# TEMPORAL ATTENTION
# ==================================================

class TemporalAttention(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):

        scores = self.attention(x)

        weights = torch.softmax(scores, dim=1)

        context = torch.sum(
            weights * x,
            dim=1
        )

        return context, weights


# ==================================================
# MODEL 2: BIDIRECTIONAL LSTM + ATTENTION
# ==================================================

class BiLSTMAttentionClassifier(nn.Module):

    def __init__(
        self,
        input_dim=FEATURE_DIM,
        hidden_dim=64,
        num_layers=2,
        num_classes=8,
        dropout=0.3
    ):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.attention = TemporalAttention(
            hidden_dim * 2
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes)
        )

    def forward(self, x, return_attention=False):

        x = self.projection(x)

        output, _ = self.bilstm(x)

        context, weights = self.attention(output)

        logits = self.classifier(context)

        if return_attention:
            return logits, weights

        return logits


# ==================================================
# POSITIONAL ENCODING
# ==================================================

class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_length=SEQUENCE_LENGTH,
        dropout=0.1
    ):

        super().__init__()

        self.dropout = nn.Dropout(dropout)

        position = torch.arange(
            max_length,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32
            ) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_length, d_model)

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        x = x + self.pe[:, :x.size(1)]

        return self.dropout(x)


# ==================================================
# MODEL 3: TRANSFORMER ENCODER
# ==================================================

class TransformerClassifier(nn.Module):

    def __init__(
        self,
        input_dim=FEATURE_DIM,
        d_model=64,
        nhead=4,
        num_layers=2,
        num_classes=8,
        dropout=0.3
    ):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model)
        )

        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            dropout=dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x):

        x = self.projection(x)

        x = self.positional_encoding(x)

        x = self.encoder(x)

        pooled = x.mean(dim=1)

        logits = self.classifier(pooled)

        return logits


# ==================================================
# MODEL FACTORY
# ==================================================


def build_model(
    model_name,
    num_classes=8,
    input_dim=327
):

    model_name = model_name.lower()

    if input_dim <= 0:

        raise ValueError(
            "Input dimension must be positive."
        )

    if num_classes <= 0:

        raise ValueError(
            "Number of classes must be positive."
        )

    if model_name == "lstm":

        return LSTMClassifier(
            input_dim=input_dim,
            num_classes=num_classes
        )

    elif model_name == "bilstm_attention":

        return BiLSTMAttentionClassifier(
            input_dim=input_dim,
            num_classes=num_classes
        )

    elif model_name == "transformer":

        return TransformerClassifier(
            input_dim=input_dim,
            num_classes=num_classes
        )

    else:

        raise ValueError(
            f"Unknown model architecture: {model_name}"
        )



def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ==================================================
# ARCHITECTURE TEST
# ==================================================

def main():

    dummy_input = torch.randn(
        16,
        SEQUENCE_LENGTH,
        FEATURE_DIM
    )

    model_names = [
        "lstm",
        "bilstm_attention",
        "transformer"
    ]

    print("\nMODEL ARCHITECTURE TEST")
    print("=" * 50)

    for name in model_names:

        model = build_model(name)

        model.eval()

        with torch.no_grad():

            output = model(dummy_input)

        print(f"\nModel: {name}")
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")

        print(
            f"Trainable parameters: "
            f"{count_parameters(model):,}"
        )

        assert output.shape == (16, 8)

        assert torch.isfinite(output).all()

    print("\nAll architecture tests passed.")


if __name__ == "__main__":
    main()
