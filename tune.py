import torch
import torch.nn as nn
import optuna
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from sequence_model import HybridModel
from dataloader import get_rsna_loaders

TUNE_EPOCHS = 5


def objective(trial, csv_file: str, img_dir: str, device: str):
    lstm_hidden_size = trial.suggest_categorical("lstm_hidden_size", [256, 512, 1024])
    lstm_num_layers = trial.suggest_int("lstm_num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    lambda_ae = trial.suggest_float("lambda_ae", 0.01, 0.3)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    model = HybridModel(
        lstm_hidden_size=lstm_hidden_size,
        lstm_num_layers=lstm_num_layers,
        dropout=dropout,
    ).to(device)

    head = nn.Linear(model.sequence_module.output_size, 2).to(device)

    optimizer = AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=TUNE_EPOCHS)
    criterion_ce = nn.CrossEntropyLoss()
    criterion_mse = nn.MSELoss()

    train_loader, val_loader = get_rsna_loaders(csv_file, img_dir, batch_size=batch_size, max_samples=500)

    for _ in range(TUNE_EPOCHS):
        model.train()
        head.train()
        for image_tensor, _, labels in train_loader:
            image_tensor = image_tensor.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            gf, sf, recon = model(image_tensor)
            loss = criterion_ce(head(sf), labels) + lambda_ae * criterion_mse(recon, image_tensor)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    head.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for image_tensor, _, labels in val_loader:
            image_tensor = image_tensor.to(device)
            labels = labels.to(device)
            _, sf, _ = model(image_tensor)
            preds = head(sf).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def run_tuning(csv_file: str, img_dir: str, n_trials: int = 30, device: str = "cuda"):
    study = optuna.create_study(direction="maximize", study_name="rsna_pneumonia_tuning")
    study.optimize(
        lambda trial: objective(trial, csv_file, img_dir, device),
        n_trials=n_trials,
    )

    print("\n=== En İyi Hiperparametreler ===")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print(f"  Val Accuracy: {study.best_value:.4f}")

    return study.best_params


if __name__ == "__main__":
    CSV_FILE = "data/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv"
    IMG_DIR = "data/rsna-pneumonia-detection-challenge/stage_2_train_images"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    best_params = run_tuning(CSV_FILE, IMG_DIR, n_trials=30, device=DEVICE)
