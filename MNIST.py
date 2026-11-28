import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn


# MNIST herunterladen
train_data = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)


test_data = datasets.MNIST(
    root = "./data",
    train = False,
    download = True,
    transform = transforms.ToTensor()
)

train_loader = DataLoader(train_data, batch_size=64,shuffle=True)
test_loader = DataLoader(test_data, batch_size = 64,shuffle=False)




class MLP(nn.Module):
    def __init__(self,input_size,hidden_size,output_size):
        super().__init__()

        self.flatten= nn.Flatten()
        self.layer1= nn.Linear(input_size,hidden_size)
        self.relu = nn.ReLU()
        self.layer2 =nn.Linear(hidden_size,output_size)


    def forward(self, x):
        x = self.flatten(x)
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x



model = MLP(784,128,10)




calc_loss = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = calc_loss(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print( "training error: \n",
        f"Epoch {epoch+1}/{epochs}, "
        f"Loss: {running_loss / len(train_loader):.4f}"
    )

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")



import matplotlib.pyplot as plt

model.eval()

images, labels = next(iter(test_loader))

with torch.no_grad():
    outputs = model(images)
    predictions = torch.argmax(outputs, dim=1)

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)

    plt.imshow(images[i].squeeze(), cmap="gray")

    plt.title(
        f"True: {labels[i].item()}\n"
        f"Pred: {predictions[i].item()}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()