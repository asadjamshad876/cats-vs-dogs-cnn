# Cats vs Dogs: CNN Model Development and Evaluation

Deep Learning assignment. Two CNNs are trained on the same data split and compared: a CNN built **from scratch** (a simple baseline and then an improved version) and a **transfer-learning** model (MobileNetV2). The best from-scratch model is also published on Hugging Face and used in a small web app.

**Student:** Muhammad Asad Jamshad | **Instructor:** Abubakar Shabbir | **Date:** 9th Dec 2026
**GitHub:** https://github.com/asadjamshad876/cats-vs-dogs-cnn

## Quick links
| What | Link |
|---|---|
| Notebook (code, outputs, explanations, theory) | [`DeepLearning_Assignment_1.ipynb`](DeepLearning_Assignment_1.ipynb) |
| CNN 1 model on Hugging Face | *(add link after publishing: https://huggingface.co/YOUR_USERNAME/cnn1-cats-vs-dogs)* |
| Live web app (cat / dog / neither) | *(add link after publishing: https://huggingface.co/spaces/YOUR_USERNAME/cat-dog-or-neither)* |
| Web app source code | [`cat-dog-app/`](cat-dog-app/) |

## Project description
Binary image classification (cat vs dog) with TensorFlow/Keras. The notebook covers data preparation, a from-scratch CNN (baseline and improved), a MobileNetV2 transfer-learning model, evaluation of all models on the same test set, and a theoretical overview of ANN, RNN, LSTM, GRU, autoencoders, GANs, and Transformers.

## Dataset
- **Source:** Kaggle "Cat and Dog" dataset, https://www.kaggle.com/datasets/tongpython/cat-and-dog (downloaded as `Cat_vs_Dogs_Dataset.zip`).
- **Size:** 10,028 valid images (5,011 cats, 5,017 dogs), 2 classes, balanced, so no imbalance handling was needed.
- **Image size:** varies; all images are resized to 128x128 RGB. Pixel values are scaled to 0-1 by a `Rescaling` layer inside each from-scratch model (MobileNetV2 uses its own scaling to -1..1).
- **Labels:** cat = 0, dog = 1 (one sigmoid output = probability of "dog").
- **Split (stratified, seed 42):** train 7,019 / validation 1,504 / test 1,505 (70/15/15). The original train/test folders were merged first. Validation is used for early stopping and for choosing the best epoch. The test set is used only for the final evaluation of each model.
- **Data check:** a few exact duplicate pictures exist in the data (5 of the 1,505 test images also appear in the training set). That could raise test accuracy by at most 0.33 percentage points, so it does not change the conclusions.
- The dataset is **not** included in this repo. Download it from the link above.

## Models
| | CNN 1A (from scratch, baseline) | CNN 1B (from scratch, improved) | CNN 2 (transfer learning) |
|---|---|---|---|
| Architecture | 3x (Conv + ReLU + MaxPool), Flatten, Dense 128, Dropout 0.5, Sigmoid | Data augmentation, 4 blocks of 2x (Conv + BatchNorm + ReLU) + MaxPool + Dropout (32/64/128/256 filters), GlobalAvgPool, Dense 128, Dropout 0.5, Sigmoid | MobileNetV2 (ImageNet weights) + GlobalAvgPool + Dropout 0.3 + Sigmoid |
| Pretrained weights | none | none | MobileNetV2 base (frozen) |
| Trained layers | all | all | only the new head (1,281 weights) |
| Parameters | 3,304,769 | 1,799,009 | 2,259,265 (1,281 trained) |
| Loss / optimizer | Binary cross-entropy / Adam, lr 0.001 | Binary cross-entropy / Adam, cosine schedule, peak lr 0.001 with 2-epoch warm-up, L2 1e-4 | Binary cross-entropy / Adam, lr 0.001 |
| Batch / epochs | 32 / up to 20, early stopping (patience 3, val loss) | 32 / 30, early stopping (patience 10, val accuracy) | 32 / up to 10, early stopping (patience 3, val loss) |

Why 1B improves on 1A: augmentation and a lighter classifier (GlobalAvgPool instead of Flatten) reduce memorising, BatchNorm stabilises training, deeper blocks learn richer features, and the learning-rate schedule lets the model settle.

## Results (test set, 1,505 images)
| Metric | CNN 1A baseline | CNN 1B improved | CNN 2 MobileNetV2 |
|---|---|---|---|
| Accuracy | 0.7801 | 0.9229 | 0.9834 |
| Precision | 0.7890 | 0.9027 | 0.9764 |
| Recall | 0.7649 | 0.9482 | 0.9907 |
| F1 | 0.7768 | 0.9249 | 0.9835 |
| Test errors | 331 | 116 | 25 |
| Confusion matrix [[cat>cat, cat>dog], [dog>cat, dog>dog]] | [[598, 154], [177, 576]] | [[675, 77], [39, 714]] | [[734, 18], [7, 746]] |
| Training time (T4) | 2.0 min | 12.3 min | 0.9 min |
| Inference time, whole test set | 3.1 s | 1.2 s | 7.0 s |

Notes: the baseline numbers come from the first run (an earlier split of the same 10,028 images, same sizes); everything else was measured on the split described above. Inference times depend on the measurement method (the first call on a GPU is slow) and on loading overhead, so compare them only roughly. GPU training is not perfectly repeatable: a second CNN 2 run gave 0.9814 instead of 0.9834.

**Interpretation.** The baseline overfits: training accuracy keeps rising while validation loss starts to increase after about epoch 5. The improved CNN 1B reduces this clearly (train and validation accuracy are close) and gains about 14 points of accuracy without any pretrained weights, but it needs the longest training. CNN 2 is the most accurate, makes about 4 times fewer mistakes than CNN 1B, and trains fastest because only a small head is trained; the price is dependence on weights pretrained on ImageNet. CNN 1B mistakes are mostly cats predicted as dogs (77 vs 39), often dark cats, cluttered or dim scenes and pictures with several animals.

## Web app and Hugging Face
- `cat-dog-app/` contains a FastAPI backend and a Streamlit page: upload a photo and get **cat**, **dog** or **neither**.
- Method: an ImageNet-pretrained MobileNetV2 first checks "is this a cat or a dog at all?"; only then does CNN 1B (from scratch) decide cat vs dog. A single sigmoid model cannot say "neither" reliably, so this two-stage design is used. The trade-offs and measured limits are in `cat-dog-app/README.md`: about 6% of real cat/dog photos are wrongly called "neither", and the check is not validated on real photos of other animals.
- Model on Hugging Face: *(link, see Quick links)*. Web app on Hugging Face Spaces: *(link, see Quick links)*.

## Environment (Google Colab, T4 GPU)
Python 3.13.16, TensorFlow 2.21.0, NumPy 2.4.6, scikit-learn 1.6.1, Matplotlib 3.10.0 (the notebook prints the exact versions in section 1).

## How to run
1. Download the dataset from the Kaggle link, unzip it, and put the folder `Cat_vs_Dogs_Dataset` (with `training_set` and `test_set`) in Google Drive at `MyDrive/Deep_Learning_Assignment/`. To use another location, change `DRIVE_DIR` in the dataset cell of the notebook.
2. Open `DeepLearning_Assignment_1.ipynb` in Google Colab and set the runtime to **T4 GPU**.
3. Run all cells from top to bottom (Runtime -> Run all). It takes about 20 minutes and saves `cnn1_improved.keras` and `results.json`.
4. To run the web app on your computer, see `cat-dog-app/README.md`.

## Files
- `DeepLearning_Assignment_1.ipynb`: full notebook with outputs and explanations
- `cat-dog-app/`: Streamlit + FastAPI web app, tests, Hugging Face model card
- `README.md`: this file

## References
- Kaggle dataset: https://www.kaggle.com/datasets/tongpython/cat-and-dog
- Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
- Ioffe and Szegedy, "Batch Normalization", 2015; Srivastava et al., "Dropout", 2014; Kingma and Ba, "Adam", 2015.
- TensorFlow/Keras documentation: https://www.tensorflow.org/
- scikit-learn documentation: https://scikit-learn.org/
- Code was written with help from an AI assistant (Claude by Anthropic); I ran it, checked the results and wrote the discussion myself. *(keep or edit so this is true and allowed by your program's rules)*
