import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms, datasets
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import time
import numpy as np
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Hyperparameter list to note
# -> Loss function = Cross entropy
# -> Optimizer function = Adam
# -> Learning rate of optimizer = 1e-3
# -> Number of epochs = 15 
# -> Batch size = 32


# Can do pre-processing via transforms.Compose
## transforms.RandomHorizontalFlip() --> Random..
## transforms.Grayscale(num_output_channels=1)
## transforms.RandomAffine(degrees, translate=None, scale=None...)

print("Loading datasets...")
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    #transforms.Grayscale(num_output_channels=1),
    transforms.RandomAffine(0, translate=(0.1,0.1), scale=(0.9,1.2)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                     std=[0.229,0.224,0.225])
])

validation_test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                        std=[0.229,0.224,0.225])
])

full_train_dataset = datasets.ImageFolder(
    "dataset/train",
    transform=train_transform
)

#splitting the training set into validation and training exclusively

validation_split_ratio = 0.2

train_size = int((1 - validation_split_ratio) * len(full_train_dataset))
validation_size = len(full_train_dataset) - train_size

train_dataset, validation_dataset = random_split(
    full_train_dataset,
    [train_size, validation_size]
)

validation_dataset.dataset.transform = validation_test_transform

test_dataset = datasets.ImageFolder(
    "dataset/test",
    transform=validation_test_transform
)
print("Done!")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model = resnet18(weights=ResNet18_Weights.DEFAULT)

# for name, param in model.named_parameters():
#     if "layer4" not in name and "fc" not in name:
#         param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 3)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=1e-4, weight_decay=1e-4)
num_epochs = 15

train_losses = []
validation_losses = []
best_validation_loss = float('inf')
print("Starting training...")
# initiate a training loop that does validation after every instance of training
for i in range(num_epochs):
    print("Epoch " + str(i+1) + ":")
    print("Training...")
    model.train()
    train_running_loss = []
    for batch, labels in tqdm(train_loader):
        batch = batch.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(batch)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_running_loss.append(loss.item())

    training_loss = np.mean(train_running_loss)
    train_losses.append(training_loss)

    #validation

    print("Validation...")
    model.eval()
    validation_running_loss = []

    with torch.no_grad():
        for batch, labels in tqdm(validation_loader):
            batch = batch.to(device)
            labels = labels.to(device)

            outputs = model(batch)
            loss = criterion(outputs, labels)

            validation_running_loss.append(loss.item())
    
    

    validation_loss = np.mean(validation_running_loss)
    validation_losses.append(validation_loss)


# then perform testing procedures - used to get metrics
print("Begin testing...")
model.eval()

all_predictions = []
all_labels = []

total_inference_time = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        start = time.time()

        outputs = model(images)

        end = time.time()

        total_inference_time += (end - start)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
print("Done!")

accuracy = accuracy_score(all_labels, all_predictions)
precision = precision_score(all_labels, all_predictions, average='macro')
recall = recall_score(all_labels, all_predictions, average='macro')
f1 = f1_score(all_labels, all_predictions, average='macro')
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 score:", f1)

detection_time = total_inference_time / len(test_dataset)
print("Average Detection Time per Image:", detection_time)

# Training figure saving procedure
plt.figure()
plt.scatter(range(1,num_epochs+1), train_losses, color='blue')
plt.title("Training loss")
plt.xlabel("Epoch number")
plt.ylabel("Loss")
plt.savefig("training_trajectory.png")
plt.close()

# Validation figure saving procedure
plt.figure()
plt.scatter(range(1,num_epochs+1), validation_losses, color='red')
plt.title("Validation loss")
plt.xlabel("Epoch number")
plt.ylabel("Loss")
plt.savefig("validation_trajectory.png")
plt.close()
