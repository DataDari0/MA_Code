
import torch
import torch.nn as nn
from pathlib import Path

from model import MLP
from dataset import get_train_loader

from config import DEVICE


def train(epochs=5, lr=0.001):
    #zu trainierendes modell laden/einstellen
    train_loader = get_train_loader()
    model = MLP().to(DEVICE)
    calc_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    #tatsächliches training in 5 schritten (ich glaube batches selbst sind kleiner)
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = calc_loss(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(
            f"Epoch {epoch+1}/{epochs}, "
            f"Loss: {running_loss / len(train_loader):.4f}"
        )

    Path("models").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        "models/mnist_mlp.pth"
    )

    print("Model saved.")

    return model


if __name__ == "__main__":
    train()
