# train_utils.py
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

def train_model(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels.float().unsqueeze(1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate_model(model, test_loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds.extend(torch.sigmoid(outputs).cpu().numpy() > 0.5)
            targets.extend(labels.cpu().numpy())
    acc = accuracy_score(targets, preds)
    return acc
