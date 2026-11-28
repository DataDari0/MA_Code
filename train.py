
import torch
import torch.nn as nn
from pathlib import Path

from model import MLP
from dataset import get_train_loader


def train(epochs=5, lr=0.001):

    train_loader = get_train_loader()
    model = MLP()
    calc_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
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
