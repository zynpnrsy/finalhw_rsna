import os
import csv
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

from model import FeatureExtractorModule, CNNFeatureExtractor
from sequence_model import HybridModel, SequenceModule
from dataloader import get_rsna_loaders


class DenseHead(nn.Module):
    def __init__(self, in_features, num_classes=2, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class FullModel(nn.Module):
    def __init__(self, lstm_hidden_size=512, lstm_num_layers=2, dropout=0.3):
        super().__init__()
        self.backbone = HybridModel(
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            dropout=dropout,
        )
        self.head = DenseHead(self.backbone.sequence_module.output_size, dropout=dropout)

    def forward(self, x):
        _, sf, recon = self.backbone(x)
        return self.head(sf), recon


class NoAEModel(nn.Module):
    def __init__(self, lstm_hidden_size=512, lstm_num_layers=2, dropout=0.3):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.cnn = CNNFeatureExtractor(128, 256)
        self.lstm = SequenceModule(256, lstm_hidden_size, lstm_num_layers, dropout)
        self.head = DenseHead(self.lstm.output_size, dropout=dropout)

    def forward(self, x):
        z = self.projection(x)
        _, seq = self.cnn(z)
        sf = self.lstm(seq)
        return self.head(sf), None


class NoLSTMModel(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.feature_extractor = FeatureExtractorModule()
        self.head = DenseHead(256, dropout=dropout)

    def forward(self, x):
        gf, _, recon = self.feature_extractor(x)
        return self.head(gf), recon


class NoAttentionModel(nn.Module):
    def __init__(self, lstm_hidden_size=512, lstm_num_layers=2, dropout=0.3):
        super().__init__()
        self.backbone = HybridModel(
            lstm_hidden_size=lstm_hidden_size,
            lstm_num_layers=lstm_num_layers,
            dropout=dropout,
        )
        self.backbone.feature_extractor.cnn.channel_attention = nn.Identity()
        self.head = DenseHead(self.backbone.sequence_module.output_size, dropout=dropout)

    def forward(self, x):
        _, sf, recon = self.backbone(x)
        return self.head(sf), recon


ABLATION_CONFIGS = {
    "Full":         lambda: FullModel(),
    "No_AE":        lambda: NoAEModel(),
    "No_LSTM":      lambda: NoLSTMModel(),
    "No_Attention": lambda: NoAttentionModel(),
}


def train_one_epoch(model, loader, optimizer, criterion_ce, criterion_mse, lambda_ae, device):
    model.train()
    total_loss = 0.0
    for image_tensor, _, labels in loader:
        image_tensor, labels = image_tensor.to(device), labels.to(device)
        optimizer.zero_grad()
        logits, recon = model(image_tensor)
        loss = criterion_ce(logits, labels)
        if recon is not None:
            loss = loss + lambda_ae * criterion_mse(recon, image_tensor)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for image_tensor, _, labels in loader:
            image_tensor = image_tensor.to(device)
            logits, _ = model(image_tensor)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    return acc, f1, auc


def plot_training_curves(name, losses, accs, f1s, aucs):
    epochs = range(1, len(losses) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, losses, color="steelblue")
    axes[0].set_title(f"{name} — Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(epochs, accs, label="Accuracy")
    axes[1].plot(epochs, f1s, label="F1-Score")
    axes[1].set_title(f"{name} — Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(epochs, aucs, color="green")
    axes[2].set_title(f"{name} — AUC-ROC")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("AUC")

    plt.tight_layout()
    plt.savefig(f"results/{name}_curves.png", dpi=150)
    plt.close()


def plot_ablation_comparison(summary):
    names = list(summary.keys())
    metrics = ["Accuracy", "F1-Score", "AUC-ROC"]
    colors = ["steelblue", "salmon", "lightgreen", "orange"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, metric in enumerate(metrics):
        values = [summary[n][metric] for n in names]
        bars = axes[i].bar(names, values, color=colors)
        axes[i].set_title(metric)
        axes[i].set_ylim(0, 1)
        axes[i].set_ylabel(metric)
        for bar, val in zip(bars, values):
            axes[i].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                fontsize=9,
            )

    plt.suptitle("Ablation Study Comparison", fontsize=14)
    plt.tight_layout()
    plt.savefig("results/ablation_comparison.png", dpi=150)
    plt.close()


def save_summary_csv(summary):
    with open("results/ablation_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Accuracy", "F1-Score", "AUC-ROC"])
        for name, metrics in summary.items():
            writer.writerow([name, f"{metrics['Accuracy']:.4f}", f"{metrics['F1-Score']:.4f}", f"{metrics['AUC-ROC']:.4f}"])


def run_ablation(csv_file, img_dir, epochs=50, lr=1e-4, weight_decay=1e-4, lambda_ae=0.1, device="cuda", max_samples=None):
    os.makedirs("results", exist_ok=True)
    train_loader, val_loader = get_rsna_loaders(csv_file, img_dir, max_samples=max_samples)

    summary = {}
    criterion_ce = nn.CrossEntropyLoss()
    criterion_mse = nn.MSELoss()

    for name, model_fn in ABLATION_CONFIGS.items():
        print(f"\n{'='*50}\nTraining: {name}\n{'='*50}")
        model = model_fn().to(device)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

        train_losses, val_accs, val_f1s, val_aucs = [], [], [], []
        best_auc = 0.0

        for epoch in range(epochs):
            loss = train_one_epoch(model, train_loader, optimizer, criterion_ce, criterion_mse, lambda_ae, device)
            acc, f1, auc = evaluate(model, val_loader, device)
            scheduler.step()

            train_losses.append(loss)
            val_accs.append(acc)
            val_f1s.append(f1)
            val_aucs.append(auc)

            if auc > best_auc:
                best_auc = auc
                torch.save(model.state_dict(), f"results/{name}_best.pt")

            print(f"Epoch {epoch+1:>3}/{epochs} | Loss: {loss:.4f} | Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

        model.load_state_dict(torch.load(f"results/{name}_best.pt", weights_only=True))
        best_acc, best_f1, best_auc = evaluate(model, val_loader, device)
        summary[name] = {
            "Accuracy": best_acc,
            "F1-Score": best_f1,
            "AUC-ROC": best_auc,
        }
        plot_training_curves(name, train_losses, val_accs, val_f1s, val_aucs)

    plot_ablation_comparison(summary)
    save_summary_csv(summary)

    print("\n=== Ablation Summary ===")
    print(f"{'Model':<15} {'Accuracy':>10} {'F1-Score':>10} {'AUC-ROC':>10}")
    for name, m in summary.items():
        print(f"{name:<15} {m['Accuracy']:>10.4f} {m['F1-Score']:>10.4f} {m['AUC-ROC']:>10.4f}")

    return summary


if __name__ == "__main__":
    CSV_FILE = "data/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
    IMG_DIR = "data/rsna-pneumonia-detection-challenge/stage_2_train_images"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    run_ablation(CSV_FILE, IMG_DIR, epochs=10, device=DEVICE, max_samples=500)

    #After running check the results folder.
    
