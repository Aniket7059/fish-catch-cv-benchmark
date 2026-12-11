# Automated Fish Species Identification, Length Estimation & Imaging-Condition Robustness Benchmark

An end-to-end computer vision pipeline for **catch-tray fisheries monitoring** using **YOLO11-seg** on the DeepFish Fish Market dataset (*Scientific Data*, 2022). The project evaluates species identification, automated length estimation (cm), and model robustness under simulated field-imaging degradations.

## 1. Motivation & Scope
Automated fisheries monitoring in real-world markets and landing sites faces noisy imaging conditions—low light, harsh glare on wet scales, camera motion, and overlapping catch. This benchmark evaluates:
1. **Species Identification & Instance Segmentation:** Fine-tuning `YOLO11n-seg` on the top 6 most represented species (652 labeled fish instances).
2. **Automated Fish Sizing:** Extracting major-axis pixel length via minimum-area rotated bounding boxes (`cv2.minAreaRect`) and converting to centimeters using leakage-free 5-fold cross-validation against homography-calibrated ground truth.
3. **Imaging-Condition Robustness Ablation:** Measuring detection count, species accuracy, and length MAE across controlled lighting, blur, and occlusion perturbations.

## 2. Dataset & Leakage-Free Split
- **Source:** DeepFish Fish Market Dataset (Zenodo `6475675`, *Scientific Data* 2022).
- **Classes (Top 6):** *Serranus scriba*, *Pagellus acarne*, *Pagellus erythrinus*, *Pagrus pagrus*, *Sepia officinalis*, *Scorpaena porcus*.
- **Split:** 58 train / 15 val / 25 held-out test images (all test images strictly matched to `size_estimation_homography_DeepFish.csv` for zero-leakage length evaluation).

## 3. Results

### Stage 1: Instance Segmentation (Validation)
- **Overall Mask mAP@50:** `0.696` | **Mask Recall:** `0.825`
- **Top well-represented species Mask mAP@50:** *Pagrus pagrus* (`0.860`), *Pagellus erythrinus* (`0.851`), *Pagellus acarne* (`0.835`).

### Stage 2: Automated Length Estimation (Clean Held-Out Test Set)
Evaluated across **96 matched fish** on **24 unseen test trays** (5-fold CV calibration scale: `0.01274 cm/pixel`):
- **Species Classification Accuracy:** `80.21%`
- **Length MAE:** `1.50 cm` (**MAPE:** `9.09%`, **$R^2$:** `0.813`)

![Fish Length Estimation](results/length_estimation_clean.png)

### Stage 3: Imaging-Condition Robustness Ablation
Using the fixed clean calibration scale (`0.01274 cm/pixel`):

| Imaging Condition | Matched Fish | Species Acc (%) | Length MAE (cm) | Length MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Clean (Baseline)** | 96 | 80.21 | 1.49 | 9.07 |
| **Low Light** | 100 | 76.00 | 1.60 | 9.65 |
| **Harsh Glare** | 89 | 75.28 | 1.33 | 7.24 |
| **Motion Blur** | 112 | 83.93 | 1.56 | 9.33 |
| **Partial Occlusion** | 82 | 76.83 | 1.76 | 9.94 |

![Image Setting Ablation](results/image_setting_ablation.png)

**Key Findings:**
- **Partial occlusion** caused the sharpest drop in matched detections (`96 → 82`) and highest sizing error (`1.76 cm MAE`), as occluded endpoints truncate the mask's major axis.
- **Harsh glare** degraded species classification the most (`80.21% → 75.28%`) by washing out fine color/scale features.
- **Mild motion blur** slightly improved detection recall and classification (`83.93%`), suggesting that smoothing high-frequency specular reflections on wet fish scales can stabilize segmentation boundaries.

## 4. Repository Structure
```text
├── notebooks/
│   └── fish_catch_cv_benchmark.ipynb   # Full Colab pipeline (Stages 1–3)
├── results/
│   ├── length_estimation_clean.png
│   ├── image_setting_ablation.png
│   └── ablation_summary.csv
└── README.md

```

## 5. Tech Stack
`Python` · `PyTorch` · `Ultralytics YOLO11-seg` · `OpenCV` · `Scikit-learn` · `Pandas` · `Matplotlib`
