# main.py
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from cnn_model import CNNFeatureExtractor
from qnn_layer import QuantumLayer
from dataset_loader import get_dataloaders
from train_utils import train_model, evaluate_model


# ---------------- Hybrid CNN + QNN Model ----------------
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNFeatureExtractor()
        self.fc_reduce = nn.Linear(16 * 7 * 7, 4)  # compress CNN output → 4 qubits
        self.qnn = QuantumLayer(n_qubits=4)
        self.fc_final = nn.Linear(4, 1)

    def forward(self, x):
        x = self.cnn(x)
        x = self.fc_reduce(x)
        x = torch.tanh(x)  # normalize to (-1, 1) range for quantum input
        x = self.qnn(x)
        x = self.fc_final(x)
        return x


# ---------------- Training Script ----------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders()

    model = HybridModel().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    epochs = 5
    train_losses, train_accs = [], []

    for epoch in range(epochs):
        loss = train_model(model, train_loader, optimizer, criterion, device)
        acc = evaluate_model(model, test_loader, device)
        train_losses.append(loss)
        train_accs.append(acc)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}, Accuracy: {acc:.4f}")

    # ---------------- Save trained model ----------------
    model_path = "hybrid_qnn_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved successfully to {model_path}")

    # Plot for training progress vs echo
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), train_losses, label="Training Loss", marker="o")
    plt.plot(range(1, epochs + 1), train_accs, label="Train Accuracy", marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Hybrid CNN + QNN Training Progress")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Confusion Matrix
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy().astype(int)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, np.array(all_preds).flatten())
    disp = ConfusionMatrixDisplay(cm, display_labels=["Non-Stone", "Stone"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix — Train Set")
    plt.show()

