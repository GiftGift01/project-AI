# COMP-472-Project
This project includes implementations of four machine learning models: Gaussian Naive Bayes, Decision Tree, Multilayer Perceptron (MLP), and Convolutional Neural Network (CNN)
# Content
naive_bayes_numpy.py - using Numppy Custom implementation of the Gaussian Naive Bayes algorithm.
naive_bayes_scikit.py- using Scikit-learn Implementation of the Gaussian Naive Bayes algorithm.
decision_tree_numpy.py - using NumPy Custom implementation of the Decision Tree algorithm.
decision_tree_scikit.py - using Scikit-learn Implementation of the Decision Tree algorithm.
mlp.py - using PyTorch Implementation of a Multilayer Perceptron (MLP).
cnn.py - using PyTorch Implementation of a Convolutional Neural Network (CNN).
data/ -  where CIFAR 10 dtatset stored
result/ - where model output is stored
# The purpose of each file
Each model is implemented in a separate file, including variants to test different configurations like the depth of the decision tree, layers sizes of MLP
Each files can handle the traininig of the model, the evaluation and outputing the results
# steps to execute your code for data pre-processing
- Please have pycharm community on your computer 
- You can clone the repos which is easily done using Github desktop
- The data/ folder will automatically download the CIFAR-10 dataset if it is not already on your computer
- To preprocess the data, including resizing, normalization, and feature extraction using a pre-trained ResNet-18, run the data_preprocessing.py script-  Resize CIFAR-10 images to match the input size of the ResNet-18 model
- You can normalize the images for better model performance
- Extract feature vectors (512-dimensional) using ResNet-18, excluding the final classification laye
- Apply Principal Component Analysis (PCA) to reduce the dimensionality of the feature vectors for better computational efficiency
# steps for running your code to train, evaluate, and apply the models
- To train the Gaussian Naive Bayes classifier on the preprocessed CIFAR-10 dataset and output performance metrics: accuracy, precision, recall, F1 score, and confusion matrices for both implementations. The script From Scratch -NumPy implementation (python naive_bayes_numpy.py) & Scikit-learn implementation (python naive_bayes_scikit.py)
- To train Decision Tree models with varying depths for 50 and 100 - Numpy & Scikit learn implemetation
- To train the MLP with a 3-layer configuration and evaluate its performance (python mlp.py)
- To train and evaluate the CNN (python cnn.py)
  # Once the Model is trained
  - Place the new images in the data/ folder
  - metrics Contains the performance metrics for each model variant & confusion_matrix contains the visual representation of each model

