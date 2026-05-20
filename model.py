import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.avg_pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        reconstruction = self.decode(z)
        return reconstruction, z

class CNNFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int = 128, out_channels: int = 256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.res_blocks = nn.Sequential(
            ResidualBlock(out_channels),
            ResidualBlock(out_channels),
        )

        self.channel_attention = ChannelAttention(out_channels, reduction=16)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, z: torch.Tensor):
        x = self.conv(z)
        x = self.res_blocks(x)
        x = self.channel_attention(x)

        global_feat = self.gap(x).flatten(1)

        b, c, h, w = x.shape
        sequence = x.view(b, c, h * w).permute(0, 2, 1)

        return global_feat, sequence

class FeatureExtractorModule(nn.Module):
    def __init__(self, latent_channels: int = 128, cnn_out_channels: int = 256):
        super().__init__()
        self.autoencoder = ConvAutoencoder(latent_channels)
        self.cnn = CNNFeatureExtractor(latent_channels, cnn_out_channels)

    def forward(self, image_tensor: torch.Tensor):
        reconstruction, z = self.autoencoder(image_tensor)
        global_features, lstm_sequence = self.cnn(z)
        return global_features, lstm_sequence, reconstruction

if __name__ == "__main__":
    model = FeatureExtractorModule(latent_channels=128, cnn_out_channels=256)
    model.eval()

    dummy = torch.randn(4, 1, 224, 224)
    with torch.no_grad():
        gf, seq, recon = model(dummy)

    print("=== FeatureExtractorModule Dimension Check ===")
    print(f"  Input           : {list(dummy.shape)}")
    print(f"  global_features : {list(gf.shape)}")
    print(f"  lstm_sequence   : {list(seq.shape)}")
    print(f"  reconstruction  : {list(recon.shape)}")
