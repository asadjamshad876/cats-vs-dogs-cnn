# Cats vs Dogs: CNN Model Development and Evaluation

This project compares two convolutional neural networks for binary cat-versus-dog image classification:

- **CNN #1:** a custom network built and trained entirely from scratch.
- **CNN #2:** transfer learning with frozen ImageNet-pretrained MobileNetV2 weights.

The complete experiment, code, visualisations, theory overview and measured outputs are in [`DeepLearning_Assignment_1.ipynb`](DeepLearning_Assignment_1.ipynb).

**Student:** Muhammad Asad Jamshad

**Instructor:** Abubakar Shabbir

**Submission date:** December 10, 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asadjamshad876/cats-vs-dogs-cnn/blob/main/DeepLearning_Assignment_1.ipynb)

## Dataset

- **Source:** [SchubertSlySchubert's Cats and Dogs dataset on Kaggle](https://www.kaggle.com/datasets/tongpython/cat-and-dog)
- **Total:** 10,028 readable RGB images across two balanced classes
- **Classes:** `cat = 0`, `dog = 1`
- **Image input:** resized to `128 x 128 x 3`
- **Training split:** 7,019 images
- **Validation split:** 1,504 images
- **Test split:** 1,505 images

The original `training_set` and `test_set` folders are merged, shuffled and split into stratified train, validation and test sets using seed `42`:

| Split | Images | Cats | Dogs |
|---|---:|---:|---:|
| Train | 7,019 | 3,507 | 3,512 |
| Validation | 1,504 | 753 | 751 |
| Test | 1,505 | 752 | 753 |

Pixel values remain `0-255` in the in-memory arrays. CNN #1 includes an internal `Rescaling(1/255)` layer, while CNN #2 uses `Rescaling(1/127.5, offset=-1)` for MobileNetV2's `[-1, 1]` input range.

The test set contains five exact duplicate images that also appear in training. This is at most a `0.33` percentage-point influence on test accuracy and does not change the comparison conclusion.

## Preprocessing

- Resize every image to `128 x 128`.
- Preserve RGB channels.
- Create a stratified `70 / 15 / 15` split with seed `42`.
- Use validation data for early stopping and the best epoch.
- Use the test set only for final evaluation.
- Apply data augmentation only to CNN #1 during training:
  horizontal flip, rotation, zoom, translation, contrast and brightness.

## CNN #1: From-scratch network

CNN #1 uses:

- Four convolutional blocks with 32, 64, 128 and 256 filters
- Two `3 x 3` convolutions per block
- Batch normalisation and ReLU after convolutions
- Max pooling after each block
- Global average pooling instead of flattening
- A 128-unit dense head with `Dropout(0.5)`
- One sigmoid output for dog probability
- Binary cross-entropy with label smoothing `0.1`
- AdamW with decoupled weight decay `0.02`
- Cosine learning-rate decay with a 3-epoch warm-up
- Batch size `32`, up to `60` epochs
- Early stopping on validation accuracy with patience `15`

The model has 1,799,009 total parameters, of which 1,796,577 are trainable.

## CNN #2: MobileNetV2 transfer learning

CNN #2 uses MobileNetV2 pretrained on ImageNet as a frozen feature extractor:

- Pretrained MobileNetV2 weights are frozen.
- Only the new head is trained:
  global average pooling, `Dropout(0.3)` and a sigmoid dense output.
- The trained head contains 1,281 parameters.
- The complete model has 2,259,265 parameters.
- Binary cross-entropy with Adam and learning rate `0.001`
- Batch size `32`, up to `10` epochs
- Early stopping on validation loss with patience `3`

CNN #1 learns image features from scratch from 7,019 training images. CNN #2 reuses features learned from ImageNet and only trains how to combine those features for cat-versus-dog classification.

## Test results

| Metric | CNN #1: From scratch | CNN #2: MobileNetV2 |
|---|---:|---:|
| Test accuracy | 95.35% | 97.94% |
| Precision | 95.47% | 97.75% |
| Recall | 95.22% | 98.14% |
| F1 score | 95.35% | 97.95% |
| Test errors | 70 / 1,505 | 31 / 1,505 |
| Training time | 24.5 min | 1.2 min |
| Inference time | 1.2 s | 0.7 s |
| Epochs run | 60 | 9 |
| Best epoch | 54 | 4 |

### Confusion matrices

Rows represent actual classes and columns represent predicted classes:

|  | Predicted cat | Predicted dog |
|---|---:|---:|
| CNN #1 actual cat | 718 | 34 |
| CNN #1 actual dog | 36 | 717 |
| CNN #2 actual cat | 735 | 17 |
| CNN #2 actual dog | 14 | 739 |

CNN #2 makes 39 fewer errors than CNN #1. Across both models, nine test images are misclassified by both, 61 are errors only for CNN #1, and 22 are errors only for CNN #2.

## Interpretation

- **CNN #1 generalisation:** the clean train-versus-test accuracy gap is `0.0276`, indicating a modest degree of overfitting.
- **CNN #2 generalisation:** the clean train-versus-test accuracy gap is `0.0082`, indicating better generalisation.
- **Accuracy:** transfer learning produced the stronger test accuracy and F1 score.
- **Error balance:** CNN #1 makes 34 cat-as-dog errors and 36 dog-as-cat errors. CNN #2 makes 17 cat-as-dog errors and 14 dog-as-cat errors.
- **Training cost:** CNN #1 runs for many more epochs and takes substantially longer; CNN #2 trains quickly because only 1,281 weights are updated.
- **Model trade-off:** CNN #2 has more total parameters and depends on external ImageNet weights, while CNN #1 learns all features from the supplied dataset.
- **Limitations:** these results represent one run and one split. GPU training is not perfectly repeatable, a few images are duplicated across splits, and all images are reduced to `128 x 128`.

## Notebook content

The notebook includes:

1. Environment and package setup
2. Dataset loading and balance analysis
3. Image preprocessing and stratified splitting
4. Shared evaluation helpers
5. CNN #1 training and evaluation
6. CNN #2 MobileNetV2 training and evaluation
7. Side-by-side model comparison
8. Overfitting, precision, recall, and interpretability discussion
9. Saved-model export
10. ANNs, RNNs, LSTMs, GRUs, autoencoders, GANs and transformers

## Environment

The recorded environment is:

- Python `3.13.18`
- TensorFlow `2.21.0`
- NumPy `2.4.6`
- Pandas `2.2.3`
- scikit-learn `1.6.1`
- Matplotlib `3.10.0`

## How to run

1. Open the notebook in Google Colab.
2. Set the runtime to **T4 GPU**.
3. Upload or mount the dataset in Google Drive.
4. Set `DRIVE_DIR` in the dataset cell if the folder is stored somewhere other than:

   ```text
   /content/drive/MyDrive/Deep_Learning_Assignment/Cat_vs_Dogs_Dataset
   ```

5. Run all notebook cells with `Runtime -> Run all`.
6. The notebook saves:

   ```text
   cat_dog_cnn_model.keras
   cat_dog_cnn_mobilenetv2.keras
   results.json
   ```

When running in Colab, these files are copied to the same `Deep_Learning_Assignment` folder in Google Drive. Download them from the notebook or Drive if needed.

## References

- SchubertSlySchubert, "Cats vs Dogs: Cats and Dogs dataset to train a DL model", Kaggle.
- Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
- Ioffe and Szegedy, "Batch Normalization", 2015.
- Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", 2014.
- Kingma and Ba, "Adam", 2015.
- Loshchilov and Hutter, "Decoupled Weight Decay Regularization", 2019.
- Szegedy et al., "Rethinking the Inception Architecture for Computer Vision", 2016.
- TensorFlow/Keras and scikit-learn documentation.
