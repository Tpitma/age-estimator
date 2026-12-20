# Real-time Age Estimation from a Webcam

A deep learning model that estimates a person's age from their face, live from a webcam.
I fine-tuned an ImageNet-pretrained ResNet-18 on ~23,000 labelled faces (UTKFace) as a
regression problem, then built a real-time app that detects faces, crops them and
predicts an age for each one, smoothed over frames.


## Results

Held-out test set (10% of UTKFace, never seen during training):

| Metric | Value |
|---|---|
| Mean absolute error | **4.58 years** |
| Median absolute error | 3.06 years |
| Predictions within 5 years | 66.9% |
| Predictions within 10 years | 88.2% |

![predicted vs true](results/pred_vs_true.png)
![error by age group](results/mae_by_age_group.png)

Trained for 12 epochs on a laptop CPU (~2 hours).

## How it works

```
webcam frame ─► face detection ─► crop + widen box ─► ResNet-18 ─► age ─► smoothing ─► overlay
               (OpenCV Haar)      (match training     (fine-tuned)        (per-face
                                    crop style)                            moving avg)
```

**Model.** Age estimation is framed as regression: the final layer of a pretrained CNN is
replaced with a single output. Targets are standardised (z-scores) and the model is trained
with L1 loss, which directly minimises mean absolute error and is less sensitive to
noisy labels than MSE.

**Training.** Transfer learning from ImageNet, AdamW, one-cycle learning-rate schedule,
mixed precision on GPU, and augmentation (random crops, flips, small rotations, colour
jitter) so the model copes with webcam lighting. The best checkpoint is chosen on a
validation split; the test split is only used once, at the end.

**Inference.** Test-time augmentation averages the prediction for each face and its mirror
image. Face boxes are widened to match how UTKFace crops are framed, otherwise the model
sees an unfamiliar, tighter crop. A light tracker matches faces between frames and keeps a
moving average of each face's age, so the number doesn't flicker.

## Project structure

```
src/
  dataset.py    UTKFace loading, deduplication, seeded splits, transforms
  model.py      AgeRegressor (backbone + regression head), checkpoint helpers
  train.py      training loop, saves checkpoints/best.pt
  evaluate.py   test-set metrics + plots into results/
  webcam.py     live webcam app (or --image for a photo)
```

## Running it

### 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

Download UTKFace (free for non-commercial research) from
[the official page](https://susanqq.github.io/UTKFace/) or the
[Kaggle mirror](https://www.kaggle.com/datasets/jangedoo/utkface-new), and put the
images in `data/UTKFace/`. File names encode the age, e.g. `26_0_1_2017....jpg.chip.jpg`.

### 3. Train

```bash
python src/train.py --data data/UTKFace --epochs 15
```

Training needs a GPU to be quick. Without one, use Google Colab (free):
Runtime > Change runtime type > T4 GPU, then

```python
!git clone https://github.com/<Tpitma>/age-estimator.git
%cd age-estimator
!pip install -q -r requirements.txt
# upload/unzip UTKFace into data/UTKFace, then:
!python src/train.py --data data/UTKFace --epochs 15
!python src/evaluate.py
```

and download `checkpoints/best.pt` to your laptop. On a Colab T4 this takes roughly
2–3 minutes per epoch. Apple Silicon Macs use the GPU automatically (MPS).

Quick check that everything works before a full run:
`python src/train.py --limit 500 --epochs 1`

### 4. Evaluate

```bash
python src/evaluate.py
```

Writes `results/metrics.json`, `results/pred_vs_true.png` and `results/mae_by_age_group.png`.

### 5. Run live

```bash
python src/webcam.py                 # q = quit, s = screenshot
python src/webcam.py --image me.jpg  # or a photo
```

Other backbones: `--arch mobilenet_v3` (faster on CPU), `--arch resnet50` or
`--arch efficientnet_b0` (usually a bit more accurate, slower to train).

## Limitations and ethics

- **This estimates apparent age, not real age.** Lighting, expression, glasses, makeup and
  camera quality all move the prediction. It shouldn't be used to make decisions about
  people (e.g. age verification).
- **Dataset bias.** UTKFace is unbalanced across age and ethnicity groups, so error is not
  equal for everyone. `evaluate.py` breaks error down by age group to make this visible;
  very young and very old faces are typically the hardest.
- **Privacy.** Everything runs locally. Frames are never stored or uploaded unless you press
  `s` to save a screenshot.
- Haar cascade detection is fast but misses side-on faces; a neural face detector
  (e.g. OpenCV's YuNet or MediaPipe) would be more robust.

## Possible extensions

- Predict a distribution over ages (classification + expected value, as in DEX) and show uncertainty
- Compare backbones and report accuracy vs. speed (FPS)
- Export to ONNX and run in the browser
- Train on extra data (e.g. APPA-REAL, which also has apparent-age labels)

## Acknowledgements

UTKFace dataset: Zhang, Song & Qi, *Age Progression/Regression by Conditional Adversarial
Autoencoder*, CVPR 2017.
