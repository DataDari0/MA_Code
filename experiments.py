import torch
from model import load_model
from dataset import get_test_loader
from evaluate import evaluate, visualize_predictions
from noise import add_fgsm_noise
from config import DEVICE


def main():

    #Normalisierung um 0 herum fehlt noch
    torch.manual_seed(42)
    model = load_model()
    model.to(DEVICE)
    test_loader = get_test_loader()
    noisy_loader = add_fgsm_noise(model,test_loader)
    accuracy = evaluate(model, noisy_loader)
    print(f"Test Accuracy: {accuracy:.2f}%")

    visualize_predictions(model, noisy_loader)


if __name__ == "__main__":
    main()