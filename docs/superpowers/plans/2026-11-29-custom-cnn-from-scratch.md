# Train Custom CNN From Scratch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Replace the pre-trained MobileNetV2 architecture in `train.ipynb` with a deep Convolutional Neural Network (CNN) built and trained from scratch on the PlantVillage dataset (38 classes, 224x224 RGB). Update `app.py` to seamlessly support the new custom CNN model.

---

## Proposed Changes

### 1. `train.ipynb`
- Update imports: Remove `MobileNetV2` and import standard CNN layers (`Conv2D`, `MaxPooling2D`, `BatchNormalization`, `Dropout`, `Flatten`, `Dense`, `Input`, `Model`, `EarlyStopping`, `ReduceLROnPlateau`).
- Replace Cell 4:
  - Define custom 4-stage convolutional neural network:
    - Block 1: `Conv2D(32, (3, 3), activation='relu', padding='same')` -> `BatchNormalization()` -> `MaxPooling2D(2, 2)`
    - Block 2: `Conv2D(64, (3, 3), activation='relu', padding='same')` -> `BatchNormalization()` -> `MaxPooling2D(2, 2)`
    - Block 3: `Conv2D(128, (3, 3), activation='relu', padding='same')` -> `BatchNormalization()` -> `MaxPooling2D(2, 2)`
    - Block 4: `Conv2D(256, (3, 3), activation='relu', padding='same')` -> `BatchNormalization()` -> `MaxPooling2D(2, 2)`
    - Dense Head: `GlobalAveragePooling2D()` (or `Flatten()`) -> `Dense(256, activation='relu')` -> `Dropout(0.5)` -> `Dense(num_classes, activation='softmax')`
  - Compile with `Adam(learning_rate=1e-3)` and `categorical_crossentropy`.
- Update Cell 5:
  - Add callbacks: `EarlyStopping(patience=5, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.2, patience=2, min_lr=1e-6)`.
- Update Cell 7:
  - Save model to `plant_disease_cnn.h5`.

### 2. `app.py`
- Update model loading logic: Check for `plant_disease_cnn.h5` first; if not yet trained/available, fall back to `plant_disease_mobilenetv2.h5`.
- Update UI footer copy from "MobileNetV2 model" to "Custom CNN model".

---

## Tasks

- [x] **Task 1: Update `train.ipynb` notebook structure**
  - Read `train.ipynb` JSON.
  - Update imports cell (Cell 0).
  - Update model definition cell (Cell 4) with the 4-block custom CNN.
  - Update training cell (Cell 5) with callbacks.
  - Update save cell (Cell 7) to save `plant_disease_cnn.h5`.
  - Write updated JSON back to `train.ipynb`.

- [x] **Task 2: Verify `train.ipynb` syntax and model construction**
  - Run a lightweight verification script to load the model construction code from the notebook and check summary/shapes.

- [x] **Task 3: Update `app.py` to support `plant_disease_cnn.h5`**
  - Add fallback logic to load `plant_disease_cnn.h5` if present, else `plant_disease_mobilenetv2.h5`.
  - Update footer label to mention Custom CNN.
  - Verify `app.py` imports and runs without error.
