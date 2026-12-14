import torch
import matplotlib.pyplot as plt
from config import DEVICE
from torch.utils.data import DataLoader,TensorDataset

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

#AI:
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


def visualize_perturbations(model, original_loader, adv_loader, n=4):
    model.eval()
    orig_images, labels = next(iter(original_loader))
    adv_images, _ = next(iter(adv_loader))
    orig_images, adv_images = orig_images.to(DEVICE), adv_images.to(DEVICE)
    n = min(n, len(orig_images))

    with torch.no_grad():
        orig_pred = model(orig_images).argmax(1)
        adv_pred = model(adv_images).argmax(1)

    # reine Differenzen, auf [0,1] geclippt (negative Werte -> 0), gleiche Skala wie die Bilder
    darker = (orig_images - adv_images).clamp(0, 1).cpu()    # um wie viel dunkler gemacht
    brighter = (adv_images - orig_images).clamp(0, 1).cpu()  # um wie viel heller gemacht

    fig, axes = plt.subplots(4, n, figsize=(1.6 * n, 7.5))
    for i in range(n):
        # Zeile 1: Original
        axes[0, i].imshow(orig_images[i].squeeze().cpu(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"True: {labels[i].item()}\nPred: {orig_pred[i].item()}", fontsize=8)

        # Zeile 2: verändertes Bild (geclippt auf [0,1])
        axes[1, i].imshow(adv_images[i].squeeze().cpu(), cmap="gray", vmin=0, vmax=1)
        color = "red" if adv_pred[i] != labels[i].to(DEVICE) else "black"
        axes[1, i].set_title(f"Pred: {adv_pred[i].item()}", fontsize=8, color=color)

        # Zeile 3: clip(Original - Verändert, 0, 1)
        axes[2, i].imshow(darker[i].squeeze(), cmap="gray", vmin=0, vmax=1)

        # Zeile 4: clip(Verändert - Original, 0, 1)
        axes[3, i].imshow(brighter[i].squeeze(), cmap="gray", vmin=0, vmax=1)

    for ax in axes.flat:
        ax.axis("off")
    row_names = ["Original", "Verändert", "Orig − Ver", "Ver − Orig"]
    for row, name in enumerate(row_names):
        axes[row, 0].text(-0.3, 0.5, name, transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right")
    plt.show()

def get_misclassified(model, original_loader, adv_loader):
    model.eval()
    orig_wrong, adv_wrong, labels_wrong = [], [], []
    with torch.no_grad():
        for (orig, labels), (adv, _) in zip(original_loader, adv_loader):
            orig, adv, labels = orig.to(DEVICE), adv.to(DEVICE), labels.to(DEVICE)
            orig_correct = model(orig).argmax(1) == labels
            adv_wrong_pred = model(adv).argmax(1) != labels
            mask = orig_correct & adv_wrong_pred  # nur Bilder, die FGSM tatsächlich umkippt
            orig_wrong.append(orig[mask])
            adv_wrong.append(adv[mask])
            labels_wrong.append(labels[mask])

    labels_wrong = torch.cat(labels_wrong)
    orig_loader = DataLoader(TensorDataset(torch.cat(orig_wrong), labels_wrong), batch_size=64, shuffle=False)
    adv_loader = DataLoader(TensorDataset(torch.cat(adv_wrong), labels_wrong), batch_size=64, shuffle=False)
    return orig_loader, adv_loader