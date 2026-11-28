
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_train_loader(batch_size=64):

    train_data = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    return DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True
    )


def get_test_loader(batch_size=64):

    test_data = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    return DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False
    )
