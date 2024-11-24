import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from sklearn.decomposition import PCA

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

resnet = resnet18(pretrained=True)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
resnet = resnet.to(device)
resnet.eval()

# Extracting feature vectors from Resnet18 for training
train_features = []
train_labels = []
with torch.no_grad():
    for image, target in train_loader:
        image = image.to(device)
        outputs = resnet(image)
        train_features.append(outputs.squeeze())
        train_labels.append(target)
    train_features = torch.cat(train_features)
    train_labels = torch.cat(train_labels)

# Extracting feature vectors from Resnet18 for testing
test_features = []
test_labels = []
with torch.no_grad():
    for image, target in test_loader:
        image = image.to(device)
        outputs = resnet(image)
        test_features.append(outputs.squeeze())
        test_labels.append(target)
    test_features = torch.cat(test_features)
    test_labels = torch.cat(test_labels)

pca = PCA(n_components=50)

train_features_pca = pca.fit_transform(train_features.cpu().numpy())
test_features_pca = pca.transform(test_features.cpu().numpy())
train_labels = train_labels.cpu().numpy()
test_labels = test_labels.cpu().numpy()
