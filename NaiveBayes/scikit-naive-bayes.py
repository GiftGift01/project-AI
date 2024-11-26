import os
import torch
import seaborn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from datapreparation import test_features_pca, train_features_pca, train_labels, test_labels
import numpy as np
from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import joblib

model_name_path = "scikit_naive_bayes_model.joblib"

if not os.path.exists(model_name_path):
    gnb2 = GaussianNB()
    gnb2.fit(train_features_pca, train_labels)
    joblib.dump(gnb2, model_name_path)
else:
    gnb2 = GaussianNB()
    gnb2 = joblib.load(model_name_path)

test_pred = gnb2.predict(test_features_pca)
accuracy = accuracy_score(test_labels, test_pred)
precision = precision_score(test_labels, test_pred, average='weighted')
recall = recall_score(test_labels, test_pred, average='weighted')
f1 = f1_score(test_labels, test_pred, average='weighted')

print("Scikit-Learn Accuracy:", accuracy)
print("Scikit-Learn Precision:", precision)
print("Scikit-Learn Recall:", recall)
print("Scikit-Learn F1-score:", f1)
print("Scikit-Learn Confusion Matrix:\n", confusion_matrix(test_labels, test_pred))
matrix = confusion_matrix(test_labels, test_pred)
axis_labels = [i for i in range(10)]
plt.figure(figsize=(10, 8))
seaborn.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=axis_labels, yticklabels=axis_labels)
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Scikit-Learn Confusion Matrix')
plt.show()
