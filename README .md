# Dogs vs Cats: Custom CNN vs Fine-Tuned VGG16

**CSCN8010 – Foundations of Machine Learning · Practical Lab: Transfer Learning**
**Sultan Akinola Atanda · 9114837**

This project compares a convolutional network trained from scratch with VGG16 (pre-trained on ImageNet) fine-tuned on the same task: classifying photos as **cat** or **dog** using the 5,000-image subset of Kaggle's Dogs vs. Cats dataset.

## Results (2,000 held-out test images)

| | Custom CNN | VGG16 fine-tuned |
|---|---|---|
| Accuracy | 83.3% | **97.7%** |
| Precision (dog) | 0.845 | **0.987** |
| Recall (dog) | 0.815 | **0.967** |
| F1-score | 0.830 | **0.977** |
| Average precision (PR curve) | 0.917 | **0.997** |
| Errors | 334 | **46** |
| Parameters | **0.98M** | 18.0M (10.4M trained) |
| Training time (CPU) | 60.6 min | **23.4 min** |
| Inference (CPU) | **≈10 ms / image** | ≈71 ms / image |

Both scores come from the **best checkpoint** of each model (lowest validation loss), reloaded from disk before testing.

## Talking points

1. **Data.** 5,000 images (1,000 / 500 / 1,000 per class for train / validation / test), exactly as defined in the class notebook. Perfectly balanced, so random guessing gives 50%. No duplicate files and no train/test leakage (MD5 check).
2. **EDA.** All RGB JPEGs, but in 2,408 different sizes and aspect ratios from 0.38 to 2.77. Cats and dogs share the same colour and brightness profile, so the models must learn **shape**, not colour. Everything is resized to 180×180.
3. **Custom CNN.** Five conv blocks (32 → 256 filters) with BatchNorm, global average pooling, dropout and on-the-fly augmentation. Unstable for the first 12 epochs, then steady once the learning rate dropped. Best checkpoint at epoch 49 of 50 (82.4% validation accuracy), **still improving**, so it is limited by training time rather than capacity.
4. **VGG16 fine-tuning.** Stage 1 trains a new head on frozen VGG16. Stage 2 unfreezes only **block 5** at a learning rate of 1e-5. Validation accuracy was 97.8% after one epoch, and the best was 98.1%. Training accuracy reaches 99.9%, so there is some overfitting, but validation accuracy never falls; the checkpoint and early stopping handle it. Blocks 1–4 are cached once (with flipped copies) to make CPU training practical.
5. **Evaluation.** VGG16 cuts errors by 86% and its precision stays above 0.98 up to 97% recall. Both models mistake small, fluffy, dark or hidden dogs for cats and get fooled by context (a cat next to a dog house). Several VGG16 "errors" are label problems, such as a cat and a puppy in the same photo.
6. **Trade-offs.** VGG16 is 18× larger and 7× slower at inference, and it is **over-confident**: 83% of its errors are made with over 99% confidence, compared with 1% for the CNN.
7. **Next steps.** Longer GPU training for the CNN, end-to-end fine-tuning with full augmentation, a global-average-pooling head for VGG16, probability calibration and lighter modern backbones (EfficientNetV2 / MobileNetV3).

## Repository structure

```
├── Vanilla CNN and Fine-Tune VGG16.ipynb   main notebook (code, charts, insights, conclusions)
├── src/
│   ├── data_pipeline.py   DogsCatsData: builds the 5k subset, scans image metadata, loads tf.data datasets
│   ├── models.py          CustomCNN and VGG16FineTuner (+ VGGPreprocess layer), with checkpoint callbacks
│   ├── evaluation.py      ModelEvaluator: metrics, confusion matrix, PR curve, failure analysis
│   └── visuals.py         LabPlots: all Plotly charts and image grids
├── requirements.txt
└── README.md
```

`data/` (images) and `models/` (saved `.keras` checkpoints, about 270 MB) are git-ignored.

## How to run

```bash
git clone https://github.com/kinghighshow/Vanilla-CNN-and-Fine-Tuned-VGG16.git
cd Vanilla-CNN-and-Fine-Tuned-VGG16
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download `train.zip` from [Kaggle: Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data) and extract it so the images are in `data/kaggle_dogs_vs_cats/train/` (`cat.0.jpg` … `dog.12499.jpg`).
2. Open `Vanilla CNN and Fine-Tune VGG16.ipynb` and run all cells. The first data cell copies the 5,000 images into `data/kaggle_dogs_vs_cats_small/`.

Runtime on a 2-core CPU was about 90 minutes in total: about 60 for the CNN and 23 for VGG16. On a GPU it takes a few minutes. Charts are interactive in Jupyter/VS Code and fall back to static images on GitHub.

## Key design decisions

- **Best checkpoints only:** both models use `ModelCheckpoint(monitor="val_loss", save_best_only=True)`, and evaluation reloads them from `models/`.
- **Feature caching for VGG16:** frozen blocks 1–4 run once per image, not once per epoch. Training images are encoded twice (original and horizontally flipped). This is mathematically the same as fine-tuning block 5 on the full network with those inputs, and much faster on a CPU.
- **Self-contained final model:** the best block 5 + head is reassembled with the frozen blocks and a serialisable `VGGPreprocess` layer, so `models/vgg16_finetuned.keras` takes raw 0–255 RGB images.

## References

- Chollet, F. *Deep Learning with Python*, 2nd ed., Chapter 8, and the CSCN8010 class notebooks `05A`–`05D`
- Simonyan & Zisserman (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG16)
- Elson et al. (2007). *Asirra: A CAPTCHA that Exploits Interest-Aligned Manual Image Categorization*, Microsoft Research
- [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)
