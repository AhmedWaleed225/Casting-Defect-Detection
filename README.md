# Casting Defect Detection (Computer Vision Quality Inspection)

## Project Status
- **Status:** Parts A (EDA) and B (data pipeline) complete; Part C (models) in progress.
- **Key finding:** 65 of 715 (9.1%) of Kaggle's official test images are copies of training images. Results will be reported on both the full and a de-duplicated test set.
- **Next:** scratch CNN baseline, then MobileNetV2 transfer learning (Part C); cost-based threshold, single test-set evaluation, Grad-CAM and a "factory conditions" robustness test (Part D).

## Business Problem
In metal foundry manufacturing, human visual inspection of cast pump impellers is slow, fatiguing, and inconsistent. The objective of this project is to build an automated computer vision system that flags defective castings (`def_front`) before they leave the factory—prioritizing **defect recall** because shipping a defective impeller to a customer costs far more in warranty claims and equipment failure than re-checking a good part.

## Setup
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Data & Exploratory Analysis (`notebooks/01_eda.ipynb`)

### Dataset Breakdown (`train/` vs. `test/`)
- **Source:** Kaggle *Casting Product Image Data for Quality Inspection* (top-view photographs of cast metal pump impellers).
- **Class Distribution:**

| Split | Defective (`def_front`) | OK (`ok_front`) | Total Images | Defect Share (%) |
| :--- | :---: | :---: | :---: | :---: |
| **`train/`** | `3,758` | `2,875` | `6,633` | `56.66%` |
| **`test/`** | `453` | `262` | `715` | `63.36%` |

### Visual & Technical Image Properties
- **What a Defect Looks Like:** Defective impellers (`def_front`) display visible surface pitting (pinholes and blowholes), rough or chipped outer edges, irregular metal burrs, and uneven dark casting cavities, whereas `ok_front` parts have smooth, uniform circular rims and clean surfaces.
- **Image Dimensions & Color Mode:** Every image across both `train/` and `test/` has an identical resolution of **`300 × 300` pixels** in **`RGB` color mode** (`3` channels), with identical values across all three channels (grayscale content stored in RGB format).
- **Raw CNN Input Format:** Loaded as a NumPy array of shape **`(300, 300, 3)`** with dtype **`uint8`**, possible range **`0–255`** (**sample: `0–254`**).

## Key EDA & Evaluation Questions

### 1. Dummy Baseline Score & Why Accuracy Is the Wrong Metric
- **Dummy Baseline Score:** A naive dummy model that always predicts the majority class (`def_front`) achieves **`56.66%` accuracy on `train/`** and **`63.36%` accuracy on `test/`** (`100%` defect recall, `63.36%` test precision)—providing zero actual inspection value since it flags every single part for manual re-checking.
- **Why Accuracy Is Misleading:** Accuracy treats both error types as equally costly. **Assuming a real factory defect rate of about `5%`**, a broken model that predicts `"OK"` for every part would score **`95%` accuracy** while allowing 100% of defective impellers to reach customers.

### 2. Which Error Costs More & Which Metric Measures It?
- **Higher-Cost Error — Missed Defect (False Negative):** Missing a defective impeller (`def_front` predicted as `ok_front`) is far more expensive than a false alarm (`ok_front` flagged for human re-inspection), as defective parts cause downstream pump failures, recalls, and reputational damage.
- **Primary Evaluation Metric — Defect Recall (Sensitivity):** Measured as $\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$, Defect Recall directly tracks the percentage of all truly defective impellers caught by the camera system—paired with **Precision** so manual re-check volume remains practical.

### 3. Why 99% Kaggle Accuracy Is Too Optimistic for a Real Factory
- **Controlled Studio Conditions:** All images in this benchmark dataset were captured under uniform studio lighting, fixed top-down camera framing, clean backgrounds, and identical `300 × 300` sizing. Real factory conveyor lines introduce variable lighting, specular glare off bare metal, oil/dust on lenses, vibration blur, and off-center part orientations.
- **Hypothesis — Pre-Augmented Dataset & Near-Duplicates:** Visual inspection of the image grid shows noticeable variation in zoom, rotation, and brightness from image to image, suggesting the dataset may contain offline augmented copies derived from a smaller set of physical impellers (which **Part B will test directly with a near-duplicate check**). If near-duplicates exist across splits, benchmark scores will look artificially optimistic compared to novel defects on a live production line.

## Part B: Data Pipeline & Near-Duplicate Check (`src/data.py`, `notebooks/02_pipeline.ipynb`)

### Reproducible Split & Pipeline Design
- **Stratified Train/Val Split:** Split the `6,633` training images `80/20` (`5,306` train / `1,327` val, `random_state=42`) stratified by class (`56.66%` defective in both) and saved exact filepaths to `splits/train.csv` and `splits/val.csv` for reproducibility.
- **`tf.data` Input Pipeline:** Resizes images to `224×224`, caches decoded images in RAM as `uint8` (`.cache()`; about 0.8 GB for train instead of 3.2 GB as float32), converts back to `float32` after the cache, applies training-only augmentation on the fly after caching, and prefetches batches of `32` (`tf.data.AUTOTUNE`).
- **Automated Guardrails (`tests/test_data.py`):** Verified via `pytest` that train and validation splits have zero overlapping files, contain zero test filenames, and differ in defect share by `< 1` percentage point. A fourth test compares file **contents** (MD5) and is marked `xfail`: it documents the known duplicate flaw in the official test set, which the filename test cannot see.

### Key Pipeline & Validation Questions

1. **Why split validation off training data and never use the test set for it?**
   - Tuning hyperparameters, augmentations, or thresholds on the test set leaks test information into modeling choices and inflates the final score. Keeping a separate validation split lets us iterate safely while preserving `test/` (`715` images) for a single unbiased final evaluation.
2. **Near-Duplicate Check (`16×16` Grayscale L2 Distance + MD5 Hashes):**
   - **65 of 715 official test images (9.1%) are copies of images in Kaggle's train folder:** 64 are byte-identical files (confirmed with MD5 hashes; 56 landed in my train split, 8 in val) plus 1 re-encoded copy (`cast_ok_0_5815.jpeg`, mean pixel difference 1.51/255).
   - The test-to-train distance histogram shows a separate spike at distance 0 with a gap until about 0.1; my stratified validation split has no such spike (minimum distance 0.04), so it contains no copies of train.
   - An earlier threshold of `L2 < 0.50` flagged 351 images (49.1%), but 0.50 sits near the median of the distribution, so it measured "fairly similar impellers", not copies. That result is withdrawn.
   - **Consequence:** final scores will be reported twice, on the full official test set (715) and on a clean test set with the 65 copies removed (650, `splits/test_clean.csv`).
3. **Augmentations Kept vs. Rejected:**
   - **Kept:** `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.25)`, `RandomZoom(0.10)`, and `RandomContrast(0.15)`—all physically realistic variations for a symmetric circular metal part moving under an overhead factory camera.
   - **Rejected:** Color/hue jitter (images are grayscale stored in 3 identical RGB channels, so fake colors never occur on the line) and heavy perspective shear or random cutout (rigid metal parts on a flat conveyor don't warp, and masking patches could hide real pinholes).
4. **Why is augmentation applied to training data only?**
   - Augmentation prevents overfitting during training by exposing the CNN to varied orientations and lighting, whereas validation and test sets must remain un-distorted so evaluation metrics stay deterministic and comparable across runs.


## Part B: Data Pipeline & Near-Duplicate Check (`src/data.py`, `notebooks/02_pipeline.ipynb`)

### Reproducible Split & Pipeline Design
- **Stratified Train/Val Split:** Split the `6,633` training images `80/20` (`5,306` train / `1,327` val, `random_state=42`) stratified by class (`56.66%` defective in both) and saved exact filepaths to `splits/train.csv` and `splits/val.csv` for reproducibility.
- **`tf.data` Input Pipeline:** Resizes images to `224×224`, caches decoded tensors in RAM (`.cache()`), applies training-only augmentation on the fly after caching, and prefetches batches of `32` (`tf.data.AUTOTUNE`).
- **Automated Guardrails (`tests/test_data.py`):** Verified via `pytest` that train and validation splits have zero overlapping files, contain zero test filenames, and differ in defect share by `< 1` percentage point.

### Key Pipeline & Validation Questions

1. **Why split validation off training data and never use the test set for it?**
   - Tuning hyperparameters, augmentations, or thresholds on the test set leaks test information into modeling choices and inflates the final score. Keeping a separate validation split lets us iterate safely while preserving `test/` (`715` images) for a single unbiased final evaluation.

2. **Near-Duplicate & Exact-Copy Check (`test/` vs. `train/`):**
   - **69 of 715 official test images (9.7%) are copies of images in Kaggle's train folder:** `64` byte-identical files (confirmed with MD5 hashes; `56` in my train split, `8` in val), `1` re-encoded copy (`cast_ok_0_5815.jpeg`, mean pixel difference `1.51/255`), and `4` mirrored copies of defective images (found by also comparing mirrored and `90°`-rotated versions; mean difference `1.28–1.72`). `65` of the copies are OK images and `4` are defective.
   - **Clean Test Set Evaluation:** In addition to reporting metrics on the full `715`-image test set, we also report results with all **69 copies removed (`646` clean test images)** so our benchmark reflects genuine generalization to unseen castings.

3. **Augmentations Kept vs. Rejected:**
   - **Kept:** `RandomRotation(0.5)` (full `±180°` rotation), `RandomZoom(0.10)`, and `RandomContrast(0.15)`—all physically realistic variations for a circular metal part moving under an overhead factory camera.
   - **Rejected:** Color/hue jitter (images are grayscale stored in 3 identical RGB channels, so fake colors never occur on the line) and heavy perspective shear or random cutout (rigid metal parts on a flat conveyor don't warp, and masking patches could hide real pinholes).
   - **Flip decision:** Inspecting a horizontally mirrored impeller revealed that flipping reverses the physical direction of the impeller blades (turning a clockwise-vaned casting into a counter-clockwise one) and mirrors the directional studio shadow. Even though the dataset contains a few mirrored images, removing `RandomFlip` and using full `360°` rotation (`RandomRotation(0.5)`) keeps the part's physical geometry faithful to real factory production.
   - **Rotated copies:** Direct pixel-by-pixel comparison caught `65` unrotated copies, and checking `90°` rotations and mirrors raised the total to `69` copies. However, raw pixel distances cannot match an image rotated by an arbitrary angle (e.g., `37°`) because every pixel shifts to new coordinates; converting each image into a **rotation-invariant radial intensity profile** (averaging pixel brightness in concentric rings from the center outward) would allow matching copies across any rotation angle.

4. **Why is augmentation applied to training data only?**
   - Augmentation prevents overfitting during training by exposing the CNN to varied orientations and lighting, whereas validation and test sets must remain un-distorted so evaluation metrics stay deterministic and comparable across runs.

5. **How do the 65 OK copies and 4 defective copies affect test metrics?**
   - Because **`65` of the `69` leaked copies are OK (`ok_front`) images**, memorizing them artificially reduces false positives on the full test set—inflating **Precision** (and **Specificity / overall Accuracy**). By contrast, only **`4` of the `453` defective test images** are copies, meaning the maximum possible inflation on **Defect Recall** is negligible: at most **`4 ÷ 453 = 0.88%`** (`< 1` percentage point).
