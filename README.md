# Gunshot Wound Method Classifier

This project aims to classify gunshot wounds into two main categories: **Entrance Wounds** (Luka Tembak Masuk) and **Exit Wounds** (Luka Tembak Keluar).

Built with Python and TensorFlow, this model uses **InceptionResNetV2** architecture and Transfer Learning to accurately recognize wound patterns from digital images.

## The Dataset
The data used here is split into two classes:
1.  **Entrance Wounds**: Usually smaller, circular, and regular in shape.
2.  **Exit Wounds**: Tend to be larger, irregular, and cause more extensive damage.

I also used data augmentation (like rotation and zoom) to create more variety in the images and stop the model from simply memorizing the training data (overfitting).

## Methodology
- **Base Model**: InceptionResNetV2 (Pre-trained on ImageNet).
- **Twist**: Added a Global Average Pooling layer and a Dropout of 0.5 to keep things stable, ending with a Dense layer (Sigmoid) for binary classification.
- **Optimizer**: Adam with a learning rate of 1e-5.
- **Training**: I froze the early layers of InceptionResNetV2 and only trained the new layers, so the model could focus on learning the specific features of gunshot wounds.

## Results
The model hit about **99% accuracy** on validation. The training graphs show it distinguishes between the two wound types really well with very little error.

## How to Run
Make sure you have these libraries installed:
```bash
pip install tensorflow numpy matplotlib pillow
```

Then just run the notebook:
`final_deep_learning.ipynb`

## Author
**Wirandy Sitinjak**
