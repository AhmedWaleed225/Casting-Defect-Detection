# Casting Defect Detection (Computer Vision Quality Inspection)

## Business Problem
In metal foundry manufacturing, human visual inspection of cast pump impellers is slow, fatiguing, and inconsistent. The objective of this project is to build an automated computer vision system that flags defective castings (`def_front`) before they leave the factory—prioritizing **defect recall** because shipping a defective impeller to a customer costs far more in warranty claims and equipment failure than re-checking a good part.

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
- **Image Dimensions & Color Mode:** Every image across both `train/` and `test/` has an identical resolution of **`300 × 300` pixels** in **`RGB` color mode** (`3` channels).
- **Raw CNN Input Format:** Loaded as a NumPy array of shape **`(300, 300, 3)`** with **`uint8`** pixel values ranging from **`0` to `255`**.

## Key EDA & Evaluation Questions

### 1. Dummy Baseline Score & Why Accuracy Is the Wrong Metric
- **Dummy Baseline Score:** A naive dummy model that always predicts the majority class (`def_front` in this balanced-to-slightly-skewed dataset) achieves **`56.66%` accuracy on `train/`** and **`63.36%` accuracy on `test/`**—providing zero actual inspection value since it flags every single part as defective.
- **Why Accuracy Is Misleading:** Accuracy treats both error types as equally costly. On a real production line where 95%+ of cast parts are good, a broken model that predicts `"OK"` for everything would score **95%+ accuracy** while allowing 100% of defective impellers to reach customers.

### 2. Which Error Costs More & Which Metric Measures It?
- **Higher-Cost Error — Missed Defect (False Negative):** Missing a defective impeller (`def_front` predicted as `ok_front`) is far more expensive than a false alarm (`ok_front` flagged for human re-inspection), as defective parts cause downstream pump failures, recalls, and reputational damage.
- **Primary Evaluation Metric — Defect Recall (Sensitivity):** Measured as $\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$, Defect Recall directly tracks the percentage of all truly defective impellers caught by the camera system (paired with Precision / False Positive Rate to keep manual re-check volume practical).

### 3. Why 99% Kaggle Accuracy Is Too Optimistic for a Real Factory
- **Controlled Studio Conditions:** All images in this benchmark dataset were captured under uniform studio lighting, fixed top-down camera framing, clean backgrounds, and identical `300 × 300` sizing. Real factory conveyor lines introduce variable lighting, specular glare off bare metal, oil/dust on lenses, vibration blur, and off-center part orientations.
- **Pre-Augmented Lab Dataset vs. Unseen Production Defects:** The Kaggle dataset contains offline rotated/augmented copies derived from a limited batch of physical impellers—meaning near-duplicate parts make test scores look artificially high, whereas novel defect shapes or lighting shifts on a live production line will degrade real-world accuracy without domain-specific data augmentation and threshold calibration.
