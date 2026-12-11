import torch
from model import load_model
from dataset import get_test_loader
from evaluate import evaluate, visualize_predictions
from noise import add_fgsm_noise
from config import DEVICE
from IBP import *

def main():

    #Normalisierung um 0 herum fehlt noch
    torch.manual_seed(42)
    model = load_model()
    model.to(DEVICE)
    test_loader = get_test_loader()
    #noisy_loader = add_fgsm_noise(model,test_loader)
    #accuracy = evaluate(model, noisy_loader)
    #print(f"Test Accuracy: {accuracy:.2f}%")
    #visualize_predictions(model, noisy_loader)
    verified = verify(test_loader,model,0.01)
    counter = 0
    verified_images = []
    unverified_images =[]
    for i in verified:
        if i >= 0:
            verified_images.append(i)
        else:
            unverified_images.append(i)
    print("verification rate: ", len(verified_images)/(len(verified_images)+len(unverified_images)))

if __name__ == "__main__":
    main()