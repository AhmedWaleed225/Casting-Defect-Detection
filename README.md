# Casting Defect Detection (Computer Vision Quality Inspection)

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
- **`tf.data` Input Pipeline:** Resizes images to `224×224`, caches decoded tensors in RAM (`.cache()`), applies training-only augmentation on the fly after caching, and prefetches batches of `32` (`tf.data.AUTOTUNE`).
- **Automated Guardrails (`tests/test_data.py`):** Verified via `pytest` that train and validation splits have zero overlapping files, contain zero test filenames, and differ in defect share by `< 1` percentage point.

### Key Pipeline & Validation Questions

1. **Why split validation off training data and never use the test set for it?**
   - Tuning hyperparameters, augmentations, or thresholds on the test set leaks test information into modeling choices and inflates the final score. Keeping a separate validation split lets us iterate safely while preserving `test/` (`715` images) for a single unbiased final evaluation.
2. **Near-Duplicate Check (`16×16` Grayscale L2 Distance):**
   - Measuring pairwise `16×16` L2 distances shows **`351` of `715` test images (`49.1%`)** have a near-twin in `train/` (`L2 < 0.50`), and visual inspection of the 8 closest pairs confirms they are the same physical impellers under slight rotation, zoom, or brightness shifts. Because nearly half the test set consists of near-duplicates seen during training, high test accuracy on this benchmark overestimates real-world factory performance on completely unseen castings.
3. **Augmentations Kept vs. Rejected:**
   - **Kept:** `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.25)`, `RandomZoom(0.10)`, and `RandomContrast(0.15)`—all physically realistic variations for a symmetric circular metal part moving under an overhead factory camera.
   - **Rejected:** Color/hue jitter (images are grayscale stored in 3 identical RGB channels, so fake colors never occur on the line) and heavy perspective shear or random cutout (rigid metal parts on a flat conveyor don't warp, and masking patches could hide real pinholes).
4. **Why is augmentation applied to training data only?**
   - Augmentation prevents overfitting during training by exposing the CNN to varied orientations and lighting, whereas validation and test sets must remain un-distorted so evaluation metrics stay deterministic and comparable across runs.
