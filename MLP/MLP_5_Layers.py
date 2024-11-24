import seaborn
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
from datapreparation import device, train_loader, test_loader, train_features_pca, train_labels, train_features, test_features_pca, test_labels
import matplotlib.pyplot as plt
import os

class MLP_5_Layers(nn.Module):
    def __init__(self):
        super(MLP_5_Layers, self).__init__()
        self.linear1 = nn.Linear(50, 512)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(512, 512)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(512, 512)
        self.relu3 = nn.ReLU()
        self.linear4 = nn.Linear(512, 512)
        self.batchnorm = nn.BatchNorm1d(512)
        self.relu4 = nn.ReLU()
        self.linear5 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        x = self.batchnorm(x)
        x = self.relu4(x)
        x = self.linear5(x)
        return x

train_features_tensor = torch.tensor(train_features_pca, dtype=torch.float32)
train_labels_tensor = torch.tensor(train_labels, dtype=torch.long)
train_dataset = TensorDataset(train_features_tensor, train_labels_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

mlp = MLP_5_Layers().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(mlp.parameters(), lr=0.1, momentum=0.9)
model_name_path = "MLP_5_Layers_model.pth"
if not os.path.exists(model_name_path):
    mlp.train()
    num_epochs = 50
    for epoch in range(num_epochs):
        for image, label in train_loader:
            outputs = mlp(image.to(device))
            loss = criterion(outputs, label.to(device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print("Epoch : " + str(epoch))

    torch.save(mlp.state_dict(), model_name_path)
else:
    mlp = MLP_5_Layers().to(device)
    mlp.load_state_dict(torch.load(model_name_path))

test_features_tensor = torch.tensor(test_features_pca, dtype=torch.float32)
test_labels_tensor = torch.tensor(test_labels, dtype=torch.long)
test_dataset = TensorDataset(test_features_tensor, test_labels_tensor)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

mlp.eval()
all_labels = torch.tensor([])
all_predictions = torch.tensor([])
correct = 0
total = 0
with torch.no_grad():
    for image, label in test_loader:
        outputs = mlp(image.to(device))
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
