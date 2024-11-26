# COMP-472-Project
This project includes implementations of four machine learning models: Gaussian Naive Bayes, Decision Tree, Multilayer Perceptron (MLP), and Convolutional Neural Network (CNN).<br />
By Rohan Das (40177213) & Ayibiowu Gift (40126394)  <br />

# Note: 
1. The accuracy of the model varies based on the computer.
2. The code was was developed using a GPU (CUDA).
# Content
- datapreparation.py - Preparation of the datasets that will be used for all the models. A GPU were used to run the models. <br />
- NaiveBayes Folder. Within that folder, it contains the implementation for the numpy and scikit including their variants. <br />
- DecicisionTree Folder. Within that folder, it contains the implementation for the numpy and scikit including their variants. <br />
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

# Large Models
To store the large CNN models, we used Git LFS. You must have Git LFS installed to be able to run the CNN and MLP models.

