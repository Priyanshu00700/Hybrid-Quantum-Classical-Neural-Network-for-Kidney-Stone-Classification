# dataset_loader.py
import os
import re
from sklearn.model_selection import train_test_split
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class StoneDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("L")  # grayscale

        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)

def get_dataloaders(data_dir="Kindey Stone Dataset\\Kindey Stone Dataset\\Augmented", batch_size=16, test_size=0.4):
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])

    all_images, all_labels = [], []

    for label_name, label_value in zip(["Stone", "Non-Stone"], [1, 0]):
        folder = os.path.join(data_dir, label_name)
        for file in os.listdir(folder):
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                all_images.append(os.path.join(folder, file))
                all_labels.append(label_value)

    # Group by base ID (ignore augmentation suffixes)
    base_to_images = {}
    pattern = re.compile(r"(.+_I\d+)(?:_[A-Z]+)?\..+")
    for img, lbl in zip(all_images, all_labels):
        filename = os.path.basename(img)
        match = pattern.match(filename)
        if match:
            base = match.group(1)  # P037_FA_M_S_I01
            base_to_images.setdefault(base, {"paths": [], "label": lbl})
            base_to_images[base]["paths"].append(img)
        else:
            print(f"Warning: could not parse filename {filename}")

    # Split by unique base ID (patient-level split)
    bases = list(base_to_images.keys())
    labels = [base_to_images[b]["label"] for b in bases]
    train_bases, test_bases = train_test_split(bases, test_size=test_size, stratify=labels, random_state=42)

    # Expand back to individual image paths
    train_images, train_labels = [], []
    test_images, test_labels = [], []
    for base in train_bases:
        train_images.extend(base_to_images[base]["paths"])
        train_labels.extend([base_to_images[base]["label"]] * len(base_to_images[base]["paths"]))
    for base in test_bases:
        test_images.extend(base_to_images[base]["paths"])
        test_labels.extend([base_to_images[base]["label"]] * len(base_to_images[base]["paths"]))

    train_dataset = StoneDataset(train_images, train_labels, transform)
    test_dataset = StoneDataset(test_images, test_labels, transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
