import torch
from torch.utils.data import DataLoader, TensorDataset
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from config import DEVICE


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



#from https://docs.pytorch.org/tutorials/beginner/fgsm_tutorial.html
def add_fgsm_noise(model, data_loader, epsilon=0.05):
    noisy_images_list = []
    labels_list = [] #damit shuffle=true keine unordnung reinbringt
    for images, labels in data_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        images.requires_grad = True
        output = model(images)

        #calculate the gradient
        loss = F.cross_entropy(output, labels)
        grad = torch.autograd.grad(loss, images)[0]

        #image = image + allowed l_inf changes * epsilon
        perturbed_image= images + epsilon * grad.sign()
        perturbed_image = torch.clamp(perturbed_image, 0,1)
        noisy_images_list.append(perturbed_image.detach())
        labels_list.append(labels)


    noised_dataset = TensorDataset(
        torch.cat(noisy_images_list),
        torch.cat(labels_list)
    )


    return DataLoader(noised_dataset, batch_size=data_loader.batch_size, shuffle= False) 
