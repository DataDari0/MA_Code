
#from: https://adversarial-ml-tutorial.org/adversarial_examples/

import torch.nn as nn
import torch
from config import DEVICE



#calculation of new bounds
def new_bounds(lower,upper, layer):
    W_p = layer.weight.clamp(min = 0)
    W_n = layer.weight.clamp(max = 0)
    bias = layer.bias
    new_lower = torch.matmul(lower, W_p.T) + torch.matmul(upper, W_n.T) + bias
    new_upper = torch.matmul(upper, W_p.T) + torch.matmul(lower, W_n.T) + bias
    return new_lower, new_upper


def bound_propagation(model, lower, upper):
    for layer in model.modules():
        if isinstance(layer,nn.Linear):
            lower,upper = new_bounds(lower, upper, layer)
        elif isinstance(layer, nn.ReLU):
            lower =lower.clamp(min= 0)
            upper= upper.clamp(min=0)
        elif isinstance(layer, nn.Flatten):
            lower = layer(lower)
            upper = layer(upper)
    return lower, upper

def intervalify(pixel_value, eps):
    lower = (pixel_value - eps).clamp(0, 1)
    upper = (pixel_value + eps).clamp(0, 1)
    return lower, upper
    
def IBP_verify(data_loader, model, eps):
    switch = []
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            lower, upper = intervalify(images,eps)
            lower, upper = bound_propagation(model,lower, upper)
            for image_index in range(len(labels)):
                class_prob = []
                for class_index in range(lower.shape[1]):
                    if(class_index != labels[image_index]):
                        class_prob.append(lower[image_index,labels[image_index]]-upper[image_index, class_index])
                switch.append(min(class_prob))
    
    return switch


def verfication_index(verified):
    counter = 0
    verified_images_index,unverified_images_index =[],[]
    for i in verified:
        if i >= 0:
            verified_images_index.append(counter)
        else:
            unverified_images_index.append(counter)
        counter = counter + 1
    print("verification rate: ", len(verified_images_index)/(len(verified_images_index)+len(unverified_images_index))) #% berechnet von verifiziert zu nicht verifizierten bildern
    return verified_images_index, unverified_images_index


def check_verification(loader,model):
    wrong_images,wrong_labels =[],[]
    with torch.no_grad():
        for images, labels in loader:
            pred = model(images).argmax(1)
            wrong_images.append(images[pred !=labels])
            wrong_labels.append(labels[pred != labels])

    num_wrong = sum(t.shape[0] for t in wrong_images)
    return num_wrong
