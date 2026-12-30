# 🌸 Flower Classification with a Custom CNN (PyTorch)

A convolutional neural network built **from scratch** (no pretrained weights) that classifies flower photos into 5 classes: daisy, dandelion, rose, sunflower and tulip.

**Test accuracy: 77.6%** on 648 unseen images (random guessing would get 20%).

![Sample test predictions](images/predictions.png)

## Dataset
[Kaggle Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition): 4,317 images, split 70/15/15 (stratified) into train, validation and test sets.

![Class distribution](images/class_distribution.png)

## Model
- 4 convolution blocks: `Conv 3×3 → BatchNorm → ReLU → MaxPool`, with 32 → 64 → 128 → 256 channels
- Classifier: `Dropout(0.5) → Linear(16384→128) → ReLU → Dropout(0.3) → Linear(128→5)`
- Input 128×128, augmentation (flips, rotations, colour jitter), Adam (lr 1e-3, weight decay 1e-4), learning-rate scheduler, 25 epochs (5.8 min on a Colab GPU)

## Results
| Metric | Value |
|---|---|
| Test accuracy | **77.62%** |
| Best validation accuracy | 78.24% (epoch 24) |
| Easiest class | Dandelion (89.2% recall) |
| Hardest class | Rose (56.4% recall), most often confused with tulip |

Validation accuracy stayed slightly above training accuracy, so the model is not overfitting (thanks to augmentation and dropout).

| Training curves | Confusion matrix |
|---|---|
| ![Training curves](images/training_curves.png) | ![Confusion matrix](images/confusion_matrix.png) |

## Run it
1. Open `CNN_23_50978_1.ipynb` in Google Colab and pick a GPU runtime.
2. Run all cells. The dataset downloads automatically with `kagglehub`.
3. To skip training, load the saved weights: `model.load_state_dict(torch.load("CNN_23-50978-1 (2).pth", map_location=device))`.

## Next steps
Transfer learning (ResNet-18 / EfficientNet), 224×224 inputs, stronger augmentation (MixUp/CutMix) and early stopping.

---
Built by Sabiha Binte Mahabub Leya for the Computer Vision and Pattern Recognition course at AIUB.
