import seaborn
import torchvision
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import os

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

index_list = []
label_counter = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0}
for i, (image, label) in enumerate(train_dataset):
    if label_counter[label] < 500:
        index_list.append(i)
        label_counter[label] += 1
    if sum(label_counter.values()) == 10 * 500:
        break
train_subset = torch.utils.data.Subset(train_dataset, index_list)

index_list = []
label_counter = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0}
for i, (image, label) in enumerate(test_dataset):
    if label_counter[label] < 100:
        index_list.append(i)
        label_counter[label] += 1
    if sum(label_counter.values()) == 10 * 100:
        break
test_subset = torch.utils.data.Subset(test_dataset, index_list)

train_loader = torch.utils.data.DataLoader(train_subset, batch_size=32, shuffle=False)
test_loader = torch.utils.data.DataLoader(test_subset, batch_size=32, shuffle=False)


class CNN_Added_Layers(nn.Module):
    def __init__(self):
        super(CNN_Added_Layers, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        self.mp1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.mp2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU()

        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU()
        self.mp3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        self.relu5 = nn.ReLU()

        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.relu6 = nn.ReLU()
        self.mp4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv7 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.relu7 = nn.ReLU()

        self.convextra1 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bnextra1 = nn.BatchNorm2d(512)
        self.reluextra1 = nn.ReLU()
        self.mpextra1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.convextra2 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bnextra2 = nn.BatchNorm2d(512)
        self.reluextra2 = nn.ReLU()

        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.bn8 = nn.BatchNorm2d(512)
        self.relu8 = nn.ReLU()
        # self.mp5 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.linear1 = nn.Linear(512, 4096)
        self.relu9 = nn.ReLU()
        self.drop1 = nn.Dropout(0.5)

        self.linear2 = nn.Linear(4096, 4096)
        self.relu10 = nn.ReLU()
        self.drop2 = nn.Dropout(0.5)

        self.linear3 = nn.Linear(4096, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.mp1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.mp2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.mp3(x)

        x = self.conv5(x)
        x = self.bn5(x)
        x = self.relu5(x)

        x = self.conv6(x)
        x = self.bn6(x)
        x = self.relu6(x)
        x = self.mp4(x)

        x = self.conv7(x)
        x = self.bn7(x)
        x = self.relu7(x)

        x = self.convextra1(x)
        x = self.bnextra1(x)
        x = self.reluextra1(x)
        x = self.mpextra1(x)

        x = self.convextra2(x)
        x = self.bnextra2(x)
        x = self.reluextra2(x)

        x = self.conv8(x)
        x = self.bn8(x)
        x = self.relu8(x)
        # x = self.mp5(x)

        x = x.view(x.size(0), -1)

        x = self.linear1(x)
        x = self.relu9(x)
        x = self.drop1(x)

        x = self.linear2(x)
        x = self.relu10(x)
        x = self.drop2(x)

        x = self.linear3(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CNN = CNN_Added_Layers().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(CNN.parameters(), lr=0.1, momentum=0.9)
model_name_path = "CNN_Added_Layers_model.pth"
if not os.path.exists(model_name_path):
    CNN.train()
    num_epochs = 50
    for epoch in range(num_epochs):
        for image, label in train_loader:
            outputs = CNN(image.to(device))
            loss = criterion(outputs, label.to(device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print("Epoch : " + str(epoch))
    torch.save(CNN.state_dict(), model_name_path)
else:
    CNN = CNN_Added_Layers().to(device)
    CNN.load_state_dict(torch.load(model_name_path))

CNN.eval()
all_labels = torch.tensor([])
all_predictions = torch.tensor([])
correct = 0
total = 0
with torch.no_grad():
    for image, label in test_loader:
        outputs = CNN(image.to(device))
        predicted = torch.argmax(outputs, dim=1)
        total += label.size(0)
        correct += (predicted == label.to(device)).sum().item()
        all_labels = torch.cat((all_labels, label), 0)
        all_predictions = torch.cat((all_predictions.to(device), predicted.to(device)), 0)

all_labels = all_labels.cpu().numpy()
all_predictions = all_predictions.cpu().numpy()
accuracy = correct / total
precision = precision_score(all_labels, all_predictions, average='weighted')
recall = recall_score(all_labels, all_predictions, average='weighted')
f1 = f1_score(all_labels, all_predictions, average='weighted')

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Confusion Matrix:\n", confusion_matrix(all_labels, all_predictions))
matrix = confusion_matrix(all_labels, all_predictions)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()
