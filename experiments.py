import torch
from torch.utils.data import Subset, DataLoader, TensorDataset
from model import load_model
from dataset import get_test_loader
from evaluate import *
from noise import add_fgsm_noise
from config import DEVICE
from IBP import *

def main():

    #variablen
    eps=0.01
    torch.manual_seed(42)

    #load model
    model = load_model()
    model.to(DEVICE)
    test_loader = get_test_loader()

    #IBP
    verified = IBP_verify(test_loader,model,eps)
    
    #gibt index der zertifizierten bilder heraus in 2 arrays
    verified_images_index, unverified_images_index = verfication_index(verified)


    #testloader wird auf gewissen index begrenzt (verfied oder unverfied)
    unverified_loader = DataLoader(Subset(test_loader.dataset, unverified_images_index), batch_size=64, shuffle=False)

    #setzt fgsm auf einen loader ein
    adv_loader = add_fgsm_noise(model, unverified_loader, epsilon=eps)
    wrong_orig_loader, wrong_adv_loader = get_misclassified(model, unverified_loader, adv_loader)

    num_wrong = len(wrong_adv_loader.dataset)
    print(f"{num_wrong} nicht verifizierte Bilder durch FGSM falsch klassifiziert")
    if num_wrong > 0:
        visualize_perturbations(model, wrong_orig_loader, wrong_adv_loader)
    
    
    

if __name__ == "__main__":
    main()