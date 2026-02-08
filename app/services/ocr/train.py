import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os

# Configuration
DATA_DIR = "data/raw"
MODEL_PATH = "data/models/digit_recognizer.pth"
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001

class EMNISTCSVDataset(Dataset):
    def __init__(self, csv_path, train=True):
        self.csv_path = csv_path
        self.train = train
        
        print(f"Loading {csv_path}...")
        # Read CSV. Assuming header=None as per standard EMNIST CSVs.
        # Format: label, pixel1...pixel784
        try:
            self.data = pd.read_csv(csv_path, header=None)
        except Exception as e:
            print(f"Error reading CSV: {e}")
            raise e
            
        self.labels = self.data.iloc[:, 0].values
        self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28)
        
        # EMNIST images are rotated 90 degrees and flipped. Need to transpose.
        # Correct orientation for EMNIST is usually .transpose(0, 2, 1) if (N, 28, 28)
        # Check visually if needed, but standard fix is transpose.
        self.images = np.transpose(self.images, (0, 2, 1))
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.uint8)
        label = int(self.labels[idx])
        
        # Apply transforms
        # ToTensor expects (H, W, C) or (H, W). Numpy image is (28, 28).
        # Need to handle potential extra dim if needed. ToTensor handles ndarray ok.
        img = self.transform(img)
        return img, label

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) # 10 digits
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train():
    # Check if data exists
    train_path = os.path.join(DATA_DIR, "emnist-digits-train.csv")
    test_path = os.path.join(DATA_DIR, "emnist-digits-test.csv")
    
    if not os.path.exists(train_path):
        print(f"Data not found at {train_path}. Please place EMNIST CSVs in data/raw.")
        return

    # Create dataset
    dataset = EMNISTCSVDataset(train_path)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("Starting training...")
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for i, (images, labels) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 100 == 99:
                print(f"[Epoch {epoch + 1}, Batch {i + 1}] Loss: {running_loss / 100:.3f}")
                running_loss = 0.0
    
    print("Training finished.")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
