# COMP-472-Project
This project includes implementations of four machine learning models: Gaussian Naive Bayes, Decision Tree, Multilayer Perceptron (MLP), and Convolutional Neural Network (CNN).<br />
By Rohan Das (40177213) & Ayibiowu Gift (40126394)
# Content
- datapreparation.py - Preparation of the datasets that will be used for all the models. A GPU were used to run the models. <br />
- GaussianNaiveBayes.py - Implementation of the Gaussiance Naive Bayes (Scikit and Numpy). No Models saved. <br />
- DecisionTree.py - Implementation of the Decision Tree (Scikit and Numpy). No models saved. <br />
- CNN Folder. Within that folder, it contains the CNN model and 2 variants. Each model has their own .py file which you can run. The models should be already saved (saved as a .pth file) as well within that folder <br />
- MLP Folder. Within that folder, it contains the MLP model and 2 variants. Each model has their own .py file which you can run. The models should be already saved (saved as a .pth file) as well within that folder <br />

# The purpose of each file
  - for the MLP and CNN folders, each model and their variants has to run independently.
  - for the Naive Bayes and Decision Tree, all the models and their variants are in the same .py that are runned sequentially. 
# Steps for running your code to train, evaluate, and apply the models 
- No need to touch the datapreparation.py file. The code has been adapted so that it can run on a GPU. 
- As mentionned above, for each CNN and MLP models (including their variants) can be runned independently. The dataprocessing will re-run every time.
- For DecisionTree and Naive Bayes, all the models and their variants will run at the same time (sequentially). 
# Once the Model is trained
- The models for CNN and MLP have already been trained and saved.
- No models have been saved for the DecisionTree and Naive Bayes (they run very quickly).

# Large Models
To store the large CNN models, we used Git LFS.

# Notes
 1. Once a confusion matrix pops up, you have to close it so that it can show the next one. This applies only for the Naive Bayes and DecisionTree.
