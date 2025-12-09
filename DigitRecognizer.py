# ------------------------------------------------------
# Kaggle MNIST Digit Recognizer
# ------------------------------------------------------

# Install Kaggle (for Colab users)
!pip install -q kaggle

# Upload kaggle.json
from google.colab import files
files.upload()

# Configure Kaggle
!mkdir ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Download dataset
!kaggle competitions download -c digit-recognizer
!unzip -q train.csv.zip
!unzip -q test.csv.zip

# ------------------------------------------------------
# Import Libraries
# ------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------
# Load & Prepare Data
# ------------------------------------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

y_train = train["label"].values
x_train = train.drop(columns=["label"]).values.reshape(-1, 1, 28, 28).astype("float32")
x_test  = test.values.reshape(-1, 1, 28, 28).astype("float32")

# Normalize
x_train = x_train / 255.0
x_test  = x_test  / 255.0

# Convert to tensor
x_train = torch.tensor(x_train)
y_train = torch.tensor(y_train, dtype=torch.long)
x_test = torch.tensor(x_test)

train_ds = TensorDataset(x_train, y_train)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)

# ------------------------------------------------------
# Build a simple CNN (LeNet style)
# ------------------------------------------------------
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.AvgPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16*4*4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(-1, 16*4*4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

model = LeNet().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ------------------------------------------------------
# Training Loop
# ------------------------------------------------------
epochs = 10
for epoch in range(epochs):
    correct = 0
    total = 0
    
    for X, y in train_dl:
        X, y = X.to(device), y.to(device)

        # Forward
        out = model(X)
        loss = loss_fn(out, y)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accuracy
        _, pred = torch.max(out, 1)
        total += y.size(0)
        correct += (pred == y).sum().item()

    print(f"Epoch {epoch+1}/{epochs} - Accuracy: {correct/total:.4f}")

# ------------------------------------------------------
# Predict test.csv
# ------------------------------------------------------
model.eval()
with torch.no_grad():
    outputs = model(x_test.to(device))
    predictions = torch.argmax(outputs, 1).cpu().numpy()

# ------------------------------------------------------
# Create Kaggle submission file
# ------------------------------------------------------
submission = pd.DataFrame({
    "ImageId": range(1, len(predictions)+1),
    "Label": predictions
})

submission.to_csv("submission.csv", index=False)
print("Saved submission.csv!")
