import seaborn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from datapreparation import test_features_pca, train_features_pca, train_labels, test_labels
import numpy as np
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import math


class GaussianNaiveBayes:
    def fit(self, x, y):
        self.targets = np.unique(y)
        self.means = {c: self.mean(x[y == c]) for c in self.targets}
        self.variance = {c: self.variance(x[y == c], self.means[c]) for c in self.targets}
        self.class_probs = self.class_probability(y)

    def class_probability(self, y):
        class_probability = {}
        for c in self.targets:
            count_c = sum(1 for label in y if label == c)
            class_probability[c] = count_c / len(y)
        return class_probability

    def mean(self, values):
        return sum(values) / len(values)

    def variance(self, values, mean_value):
        return sum((x - mean_value) ** 2 for x in values) / len(values)

    def predict(self, x):
        preds = [self.predict_single(x_i) for x_i in x]
        return np.array(preds)

    def predict_single(self, sample):
        log_probabilities = []
        for class_label in self.targets:
            prior_log = math.log(self.class_probs[class_label])
            log_likelihood = 0
            for feature_idx in range(len(sample)):
                mean = self.means[class_label][feature_idx]
                variance = self.variance[class_label][feature_idx]
                if variance == 0:
                    continue
                log_likelihood += -0.5 * (
                            math.log(2 * math.pi * variance) + ((sample[feature_idx] - mean) ** 2) / variance)
            log_probabilities.append(prior_log + log_likelihood)
        max_index = log_probabilities.index(max(log_probabilities))
        return self.targets[max_index]


gnb = GaussianNaiveBayes()
gnb.fit(train_features_pca, train_labels)

y_pred = gnb.predict(test_features_pca)

accuracy = accuracy_score(test_labels, y_pred)
precision = precision_score(test_labels, y_pred, average='weighted')
recall = recall_score(test_labels, y_pred, average='weighted')
f1 = f1_score(test_labels, y_pred, average='weighted')

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Confusion Matrix:\n", confusion_matrix(test_labels, y_pred))
matrix = confusion_matrix(test_labels, y_pred)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.show()


gnb2 = GaussianNB()
gnb2.fit(train_features_pca, train_labels)

test_pred = gnb2.predict(test_features_pca)
accuracy = accuracy_score(test_labels, test_pred)
precision = precision_score(test_labels, test_pred, average='weighted')
recall = recall_score(test_labels, test_pred, average='weighted')
f1 = f1_score(test_labels, test_pred, average='weighted')

print("Scikit-Learn Accuracy:", accuracy)
print("Scikit-Learn Precision:", precision)
print("Scikit-Learn Recall:", recall)
print("Scikit-Learn F1-score:", f1)
print("Scikit-Learn Confusion Matrix:\n", confusion_matrix(test_labels, y_pred))
matrix = confusion_matrix(test_labels, y_pred)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Scikit-Learn Confusion Matrix')
plt.show()
