import torch
from model import load_model
from dataset import get_test_loader
from evaluate import evaluate, visualize_predictions
from noise import add_noise_gaussian
from config import DEVICE


def main():
    torch.manual_seed(42)
    model = load_model()
    model.to(DEVICE)
    test_loader = get_test_loader()
    noisy_loader = add_noise_gaussian(test_loader, sigma=0.3)
    accuracy = evaluate(model, noisy_loader)
    print(f"Test Accuracy: {accuracy:.2f}%")

    visualize_predictions(model, noisy_loader)


if __name__ == "__main__":
    main()