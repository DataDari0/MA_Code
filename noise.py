import torch
from torch.utils.data import DataLoader, TensorDataset


def add_noise_gaussian(data_loader, sigma=0.1):
    noisy_images_list = []
    labels_list = []
    for images, labels in data_loader:
        noise = torch.randn_like(images) * sigma
        noisy_images = images + noise
        noisy_images = torch.clamp(noisy_images, 0, 1)
        noisy_images_list.append(noisy_images)
        labels_list.append(labels)

    noisy_dataset = TensorDataset(
        torch.cat(noisy_images_list),
        torch.cat(labels_list)
    )

    return DataLoader(
        noisy_dataset,
        batch_size=data_loader.batch_size,
        shuffle=False
    )