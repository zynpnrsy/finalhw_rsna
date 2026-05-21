import torch
import torch.nn as nn
from model import FeatureExtractorModule


class SequenceModule(nn.Module):
    def __init__(self, input_size=256, hidden_size=512, num_layers=2, dropout=0.3, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out_size = hidden_size * (2 if bidirectional else 1)
        self.layer_norm = nn.LayerNorm(lstm_out_size)
        self.dropout = nn.Dropout(dropout)
        self.output_size = lstm_out_size

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        _, (hn, _) = self.lstm(sequence)
        if self.bidirectional:
            hidden = torch.cat([hn[-2], hn[-1]], dim=1)
        else:
            hidden = hn[-1]
        return self.dropout(self.layer_norm(hidden))


class HybridModel(nn.Module):
    def __init__(
        self,
        latent_channels: int = 128,
        cnn_out_channels: int = 256,
        lstm_hidden_size: int = 512,
        lstm_num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.feature_extractor = FeatureExtractorModule(latent_channels, cnn_out_channels)
        self.sequence_module = SequenceModule(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )

    def forward(self, image_tensor: torch.Tensor):
        global_features, lstm_sequence, reconstruction = self.feature_extractor(image_tensor)
        sequence_features = self.sequence_module(lstm_sequence)
        return global_features, sequence_features, reconstruction


if __name__ == "__main__":
    model = HybridModel()
    model.eval()
    dummy = torch.randn(4, 1, 224, 224)
    with torch.no_grad():
        gf, sf, recon = model(dummy)
    print("=== HybridModel Boyut Doğrulama ===")
    print(f"  global_features  : {list(gf.shape)}     (Üye 4 Dense Head için)")
    print(f"  sequence_features: {list(sf.shape)}    (Üye 4 Dense Head için)")
    print(f"  reconstruction   : {list(recon.shape)} (AE Loss için)")
