import os
import pickle

import joblib
import seaborn
from sklearn.tree import DecisionTreeClassifier
from datapreparation import test_features_pca, train_features_pca, train_labels, test_labels
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt



# DT = DecisionTreeClassifier(criterion='gini', max_depth=100)
# DT.fit(train_features_pca, train_labels)

model_name_path = "scikit_decision_tree_100_model.pkl"

if not os.path.exists(model_name_path):
    with open(model_name_path, 'wb') as outp:
        DT = DecisionTreeClassifier(criterion='gini', max_depth=100)
        DT.fit(train_features_pca, train_labels)
        pickle.dump(DT, outp, pickle.HIGHEST_PROTOCOL)
else:
    with open(model_name_path, 'rb') as inp:
        DT = DecisionTreeClassifier(criterion='gini', max_depth=100)
        DT = pickle.load(inp)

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

