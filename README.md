# Plant Health — Plant Disease Detection

An AI-powered plant leaf disease detection web application built with **TensorFlow (MobileNetV2)**, **Gradio**, and **Groq LLM**. Upload a leaf image to screen for crop diseases across **38 PlantVillage classes** and receive simple, practical home remedies and step-by-step care instructions.

## Features

- **Leaf Disease Classification:** Uses a fine-tuned **MobileNetV2** model (`plant_disease_mobilenetv2.h5`) trained on `224×224` RGB images from the PlantVillage dataset (38 crop-disease classes).
- **Clean Web Interface:** Built with **Gradio** (`app.py`) featuring drag-and-drop or camera leaf upload, diagnosis badge (`HEALTHY` / `DISEASE INDICATED`), and model confidence score.
- **Home Remedies & Action Steps:** Integrates with the **Groq API** to generate plain-English explanations, natural home remedies, sequential action steps, and prevention tips.

## Project Structure

```text
├── app.py                                    # Gradio web app & Groq treatment guidance
├── train.ipynb                               # MobileNetV2 training notebook (PlantVillage)
├── plant_disease_mobilenetv2.h5              # Trained Keras model (38 classes)
├── class_names.json                          # Class label mapping
├── Crop_Disease_Detection_Documentation.pdf  # Project documentation (PDF)
├── Crop_Disease_Detection_Documentation.docx # Project documentation (DOCX)
└── .gitignore                                # Excludes .env, caches, and raw dataset
```

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sushrut-Yardoni/Capstone-Project-1-Plant-Dicease-Detection-.git
cd Capstone-Project-1-Plant-Dicease-Detection-
```

### 2. Install dependencies

```bash
pip install tensorflow gradio opencv-python numpy python-dotenv groq
```

### 3. Configure environment variables

Create a `.env` file in the project root with your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
# Optional: override default model (defaults to openai/gpt-oss-120b)
# GROQ_MODEL=openai/gpt-oss-120b
```

### 4. Run the application

```bash
python app.py
```

Once started, open **http://127.0.0.1:7860** in your browser.

## Model Training

The model was trained in `train.ipynb` using **MobileNetV2** (ImageNet weights, frozen base + `GlobalAveragePooling2D` + `Dense(256, relu)` + `Dropout(0.5)` + `Dense(38, softmax)`) on the **PlantVillage** dataset (`PlantVillage-Dataset/raw/color`, 54,305 images across 38 classes, 80/20 train/validation split).

> **Note:** The `PlantVillage-Dataset/` directory is excluded from version control via `.gitignore` due to its size (~2.4 GB).
