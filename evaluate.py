import torch
import matplotlib.pyplot as plt

from config import DEVICE

def evaluate(model, data_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total


def visualize_predictions(model, data_loader):
    model.eval()
    images, labels = next(iter(data_loader))
    images = images.to(DEVICE)
    with torch.no_grad():
        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)
    plt.figure(figsize=(12, 5))

    for i in range(min(10, len(images))):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i].squeeze().cpu(), cmap="gray", vmin=0, vmax=1)
        plt.title(
            f"True: {labels[i].item()}\n"
            f"Pred: {predictions[i].item()}"
        )
        plt.axis("off")
    plt.tight_layout()
    plt.show()