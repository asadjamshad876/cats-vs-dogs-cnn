# Cats vs Dogs: CNN Model Development and Evaluation

Deep Learning assignment. Two CNNs are trained on the same data split and compared: a CNN built from scratch and a transfer-learning model (MobileNetV2).

**Student:** Muhammad Asad Jamshad | **Instructor:** Abubakar Shabbir | **Date:** 8th Dec 2026
**GitHub:** https://github.com/asadjamshad876/cats-vs-dogs-cnn

## Project description
Binary image classification (cat vs dog) with TensorFlow/Keras. The notebook covers data preparation, a from-scratch CNN, a MobileNetV2 transfer-learning model, evaluation of both, and a theoretical overview of ANN, RNN, LSTM, GRU, autoencoders, GANs, and Transformers.

## Dataset
- **Source:** Kaggle Cats vs Dogs dataset, [paste the exact Kaggle page URL you downloaded it from].
- **Size:** 10,028 valid images (5,011 cats, 5,017 dogs), 2 classes, balanced, so no imbalance handling was needed.
- **Image size:** varies; all images are resized to 128x128 RGB and scaled to 0-1.
- **Split (stratified, seed 42):** train 7,019 / validation 1,504 / test 1,505 (70/15/15). The original train/test folders were merged first. The test set is used only for final evaluation.
- The dataset is **not** included in this repo. Download it from the link above.

## Models
| | CNN 1 (from scratch) | CNN 2 (transfer learning) |
|---|---|---|
| Architecture | 3x (Conv + ReLU + MaxPool), Dense 128, Dropout 0.5, Sigmoid | MobileNetV2 (ImageNet weights) + GlobalAvgPool + Dropout 0.3 + Sigmoid |
| Trained layers | all | only the new head; MobileNetV2 base frozen |
| Loss / optimizer | Binary cross-entropy / Adam (lr 0.001) | Binary cross-entropy / Adam (lr 0.001) |
| Batch/epochs | 32 / up to 20, early stopping (patience 3) | 32 / up to 15, early stopping (patience 3) |

## Results (test set)
| Metric | CNN 1 | CNN 2 |
|---|---|---|
| Accuracy | 0.7801 | 0.9821 |
| Precision | 0.7890 | 0.9789 |
| Recall | 0.7649 | 0.9854 |
| F1 | 0.7768 | 0.9821 |
| Training time | 2.0 min | 3.0 min |
| Inference time (1,505 images) | 3.1 s | 3.0 s |
| Test errors | 331 / 1505 | 27 / 1505 |

CNN 1 overfits after epoch 5 (training accuracy keeps rising while validation loss increases). CNN 2 trains and validates close together at about 98%. The transfer-learning model clearly wins, and its extra 1 minute of training is well worth it.

## Environment (Google Colab, T4 GPU)
Python 3.13.16, TensorFlow 2.21.0, NumPy 2.4.6, scikit-learn 1.6.1, Matplotlib 3.10.0.

## How to run
1. Download the dataset from the Kaggle link and put it in your Google Drive (or any folder).
2. Open `DeepLearning_Assignment_1.ipynb` in Google Colab and set the runtime to **T4 GPU**.
3. Update the dataset path (`SRC`) in the setup cell.
4. Run all cells from top to bottom (Runtime -> Run all).

## Files
- `DeepLearning_Assignment_1.ipynb`: full notebook with outputs and explanations
- `README.md`: this file

## References
- Kaggle dataset: https://www.kaggle.com/datasets/tongpython/cat-and-dog
- Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", 2018.
- TensorFlow/Keras documentation: https://www.tensorflow.org/
- scikit-learn documentation: https://scikit-learn.org/
