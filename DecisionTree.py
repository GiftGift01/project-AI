import seaborn
from sklearn.tree import DecisionTreeClassifier
from datapreparation import test_features_pca, train_features_pca, train_labels, test_labels
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, leaf=False, class_label=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.leaf = leaf
        self.class_label = class_label


class DecisionTree:
    def __init__(self, max_depth=50):
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        self.tree = self.build(X, y, 0)

    def build(self, X, y, depth):
        if self.base_case(y, depth):
            return Node(leaf=True, class_label=self.majority_class(y))

        feature, threshold = self._best_split(X, y)
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
            return Node(leaf=True, class_label=self.majority_class(y))

        left_node = self.build(X[left_mask], y[left_mask], depth + 1)
        right_node = self.build(X[right_mask], y[right_mask], depth + 1)

        return Node(feature=feature, threshold=threshold, left=left_node, right=right_node)

    def base_case(self, y, depth):
        return len(np.unique(y)) == 1 or depth == self.max_depth

    def _best_split(self, X, y):
        best_gini = float('inf')
        best_feature = None
        best_threshold = None

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                gini = self._gini_impurity(y[left_mask], y[right_mask])
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _gini_impurity(self, left_y, right_y):
        left_size = len(left_y)
        right_size = len(right_y)
        total_size = left_size + right_size

        left_gini = 1.0 - sum((np.sum(left_y == c) / left_size) ** 2 for c in np.unique(left_y))
        right_gini = 1.0 - sum((np.sum(right_y == c) / right_size) ** 2 for c in np.unique(right_y))

        gini = (left_size / total_size) * left_gini + (right_size / total_size) * right_gini
        return gini

    def majority_class(self, y):
        return np.bincount(y).argmax()

    def predict(self, X):
        def traverse(sample, node):
            if node.leaf:
                return node.class_label
            if sample[node.feature] <= node.threshold:
                return traverse(sample, node.left)
            return traverse(sample, node.right)

        return np.array([traverse(row, self.tree) for row in X])


custom_tree = DecisionTree(max_depth=50)
custom_tree.fit(train_features_pca, train_labels)
test_predictions = custom_tree.predict(test_features_pca)
accuracy = accuracy_score(test_labels, test_predictions)
precision = precision_score(test_labels, test_predictions, average='weighted')
recall = recall_score(test_labels, test_predictions, average='weighted')
f1 = f1_score(test_labels, test_predictions, average='weighted')
print("50-Depth Custom Decision Tree Accuracy:", accuracy)
print("50-Depth Custom Decision Tree Precision:", precision)
print("50-Depth Custom Decision Tree Recall:", recall)
print("50-Depth Custom Decision Tree F1-score:", f1)
print("50-Depth Custom Decision Tree Confusion Matrix:\n", confusion_matrix(test_labels, test_predictions))
matrix = confusion_matrix(test_labels, test_predictions)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('50-Depth Custom Decision Tree Confusion Matrix')
plt.show()

custom_tree = DecisionTree(max_depth=100)
custom_tree.fit(train_features_pca, train_labels)
test_predictions = custom_tree.predict(test_features_pca)
accuracy = accuracy_score(test_labels, test_predictions)
precision = precision_score(test_labels, test_predictions, average='weighted')
recall = recall_score(test_labels, test_predictions, average='weighted')
f1 = f1_score(test_labels, test_predictions, average='weighted')
print("100-Depth Custom Decision Tree Accuracy:", accuracy)
print("100-Depth Custom Decision Tree Precision:", precision)
print("100-Depth Custom Decision Tree Recall:", recall)
print("100-Depth Custom Decision Tree F1-score:", f1)
print("100-Depth Custom Decision Tree Confusion Matrix:\n", confusion_matrix(test_labels, test_predictions))
matrix = confusion_matrix(test_labels, test_predictions)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('100-Depth Custom Decision Tree Confusion Matrix')
plt.show()

# Question 3
DT = DecisionTreeClassifier(criterion='gini', max_depth=50)
DT.fit(train_features_pca, train_labels)

test_pred = DT.predict(test_features_pca)

accuracy = accuracy_score(test_labels, test_pred)
precision = precision_score(test_labels, test_pred, average='weighted')
recall = recall_score(test_labels, test_pred, average='weighted')
f1 = f1_score(test_labels, test_pred, average='weighted')

print("50-Depth Accuracy:", accuracy)
print("50-Depth Precision:", precision)
print("50-Depth Recall:", recall)
print("50-Depth F1-score:", f1)
print("Confusion Matrix:\n", confusion_matrix(test_labels, test_pred))
matrix = confusion_matrix(test_labels, test_pred)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('50-Depth Confusion Matrix')
plt.show()

DT = DecisionTreeClassifier(criterion='gini', max_depth=100)
DT.fit(train_features_pca, train_labels)

test_pred = DT.predict(test_features_pca)

accuracy = accuracy_score(test_labels, test_pred)
precision = precision_score(test_labels, test_pred, average='weighted')
recall = recall_score(test_labels, test_pred, average='weighted')
f1 = f1_score(test_labels, test_pred, average='weighted')

print("100-Depth Accuracy:", accuracy)
print("100-Depth Precision:", precision)
print("100-Depth Recall:", recall)
print("100-Depth F1-score:", f1)
print("Confusion Matrix:\n", confusion_matrix(test_labels, test_pred))
matrix = confusion_matrix(test_labels, test_pred)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('100-Depth Confusion Matrix')
plt.show()
