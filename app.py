import os
import json
import re
from html import escape

import cv2
import numpy as np
import tensorflow as tf
import gradio as gr
from dotenv import load_dotenv
from groq import Groq

# ---------------- setup ----------------
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

model = tf.keras.models.load_model("plant_disease_mobilenetv2.h5")
with open("class_names.json", "r") as f:
    class_indices = json.load(f)
class_names = {v: k for k, v in class_indices.items()}

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# ---------------- helpers ----------------
def parse_label(label: str):
    if "___" in label:
        crop, disease = label.split("___", 1)
    else:
        crop, disease = "Unknown", label
    crop = crop.replace("_", " ").strip().title()
    disease = disease.replace("_", " ").strip().title()
    is_healthy = "healthy" in disease.lower()
    return crop, disease, is_healthy

def preprocess_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image. Try a different file.")
    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def predict_topk(image_path: str, k: int = 3):
    x = preprocess_image(image_path)
    preds = model.predict(x, verbose=0)[0]
    top_idx = np.argsort(preds)[::-1][:k]
    results = []
    for i in top_idx:
        label = class_names[int(i)]
        crop, disease, healthy = parse_label(label)
        results.append({
            "crop": crop,
            "disease": disease,
            "is_healthy": healthy,
            "confidence": float(preds[i]) * 100,
        })
    return results

# ---------------- Groq advice ----------------
def get_cure_advice(crop: str, disease: str, is_healthy: bool) -> str:
    if is_healthy:
        return (
            f"### ✅ No disease detected\n"
            f"Your **{crop}** leaf looks healthy! Here is how to keep it in great shape:\n\n"
            "- **Water at the roots:** Water early in the morning directly at the soil base, avoiding wet leaves.\n"
            "- **Ensure good airflow:** Give your plants enough space so sunlight and fresh air can circulate.\n"
            "- **Regular inspection:** Check the tops and undersides of leaves weekly for early signs of pests or spots.\n"
        )

    prompt = f"""
You are an expert, friendly agricultural advisor helping a grower treat plant problems with safe, practical methods.
Crop: {crop}
Disease: {disease}

Provide simple, easy-to-understand advice in plain English without complex chemical or technical jargon.
Focus on practical home remedies and clear, sequential action steps that anyone can follow.

Reply in this EXACT markdown structure, no intro or outro:

### 🔍 What it is
A simple 1-sentence explanation of what this issue is in plain, friendly language.

### 🏡 Home Remedies & Natural Solutions
- 2-3 simple home remedies using everyday ingredients (such as baking soda spray, diluted neem oil, mild dish soap water, cinnamon powder, or milk solution) with practical preparation notes.

### 📋 Easy Steps to Follow
- **Step 1 (Immediate action):** e.g., Carefully prune and discard infected leaves with clean scissors (do not compost them).
- **Step 2 (Remedy application):** How and when to apply the spray (e.g., spray in the cool morning or late afternoon, never under hot midday sun).
- **Step 3 (Care adjustment):** Simple watering adjustment (e.g., water only at soil level, keep foliage dry).

### 🛡️ How to Prevent It
- 2-3 simple everyday tips to prevent recurrence (e.g., spacing for air circulation, morning watering, disinfecting garden tools).

Keep sentences simple, clear, actionable, and very easy to follow.
"""
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800,
        )
        content = response.choices[0].message.content
        if content and content.strip():
            content = re.sub(r"(?im)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", "", content)
            content = re.sub(r"(?i)<hr\s*/?>", "", content)
            return content.strip()
        return "> ⚠️ Groq returned an empty response. Try again."
    except Exception as e:
        return "> Treatment guidance could not be generated. Check the API configuration and try again."

# ---------------- full pipeline ----------------
EMPTY_DIAGNOSIS_HTML = """
<div class="empty-result">
  <div class="empty-result-mark" aria-hidden="true">✳</div>
  <div class="empty-result-kicker">READY WHEN YOU ARE</div>
  <h3>Your diagnosis will appear here</h3>
  <p>Upload a clear photo of one leaf, then start the analysis.</p>
</div>
"""

EMPTY_ADVICE_MARKDOWN = (
    "Add a leaf photo and run the analysis to see home remedies and easy next steps.\n\n"
    "Recommendations are AI-generated and should be reviewed before application."
)

def diagnose(image_path):
    if image_path is None:
        return (
            '<div class="inline-alert"><strong>Add a leaf photo to begin.</strong>'
            '<span>Choose a clear image of a single leaf for the best result.</span></div>',
            EMPTY_ADVICE_MARKDOWN,
        )

    try:
        results = predict_topk(image_path, k=1)
    except Exception as e:
        return (
            '<div class="inline-alert"><strong>We couldn’t analyze this image.</strong>'
            f"<span>{escape(str(e))}</span></div>",
            EMPTY_ADVICE_MARKDOWN,
        )

    top = results[0]
    crop, disease, is_healthy = top["crop"], top["disease"], top["is_healthy"]
    conf = top["confidence"]

    if is_healthy:
        color, badge, icon, result_class = "#27845a", "HEALTHY", "✓", "healthy"
    else:
        color, badge, icon, result_class = "#bd593f", "DISEASE INDICATED", "!", "disease"

    bar_w = min(max(conf, 0), 100)

    diagnosis_html = f"""
    <div class="diag-card {result_class}">
      <div class="diagnosis-topline">
        <div class="diagnosis-badge" style="--status-color:{color};">
          <span class="badge-icon">{icon}</span>{badge}
        </div>
        <span class="match-label">PRIMARY MATCH</span>
      </div>
      <h2>{escape(crop)}</h2>
      <p class="disease-name">{escape(disease)}</p>

      <div class="confidence-section">
        <div class="confidence-heading">
          <span>Model confidence</span><strong>{conf:.1f}%</strong>
        </div>
        <div class="confidence-track" role="progressbar" aria-label="Model confidence"
             aria-valuemin="0" aria-valuemax="100" aria-valuenow="{bar_w:.1f}">
          <span style="width:{bar_w:.1f}%; background:{color};"></span>
        </div>
      </div>
    </div>
    """

    advice = get_cure_advice(crop, disease, is_healthy)
    return diagnosis_html, advice

# ---------------- UI ----------------
CUSTOM_CSS = """
:root {
    --ui-canvas: #f2f5f0;
    --ui-ink: #263a2e;
    --ui-muted: #596b5f;
    --ui-soft: #65766b;
    --ui-border: #dce6dc;
    --ui-green: #2d7650;
}
.gradio-container {
    width: 100% !important;
    max-width: none !important;
    margin: 0 !important;
    padding: 28px clamp(18px, 4vw, 48px) 18px !important;
    box-sizing: border-box !important;
    color: #23352b !important;
    background: var(--ui-canvas) !important;
    font-family: "Inter", "Segoe UI", sans-serif !important;
}
body, #root, .gradio-container .main { background: var(--ui-canvas) !important; }
.gradio-container .main {
    width: 100% !important;
    max-width: 1500px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    box-sizing: border-box !important;
}
.gradio-container footer, footer { display: none !important; }
.gradio-container .prose { color: #526258; }

.app-header { margin: 4px 0 38px; }
.brand-bar { display: flex; align-items: center; gap: 12px; margin-bottom: 38px; }
.brand-mark {
    display: grid; place-items: center; width: 42px; height: 42px;
    border-radius: 14px; background: #1f6947; color: #fff;
    font-size: 20px; font-weight: 700; box-shadow: 0 6px 16px #1f694726;
}
.brand-copy { display: flex; flex-direction: column; gap: 1px; }
.brand-name { color: #193f2c; font-size: 15px; font-weight: 750; letter-spacing: -.2px; }
.brand-caption { color: #63756a; font-size: 9px; font-weight: 700; letter-spacing: 1.6px; }
.hero-eyebrow, .panel-kicker {
    color: #718379; font-size: 10px; font-weight: 750; letter-spacing: 1.7px;
}
.hero-title {
    max-width: 760px; margin: 11px 0 10px !important; color: #1f3e2d !important;
    font-family: "Inter", "Segoe UI", sans-serif !important;
    font-size: clamp(34px, 4.2vw, 52px) !important; font-weight: 680 !important;
    letter-spacing: -2.1px !important; line-height: 1.1 !important;
}
.hero-description { max-width: 690px; margin: 0 !important; color: #596b5f !important; font-size: 15px !important; line-height: 1.7 !important; }
.surface-card {
    box-sizing: border-box !important; padding: 25px !important;
    border: 1px solid #e3e9e0 !important; border-radius: 20px !important;
    background: #fff !important; box-shadow: 0 12px 32px #243c2c0a !important;
}
.panel-heading { margin: 0 0 18px; }
.panel-kicker { margin-bottom: 5px; color: #65766b; font-size: 9px; letter-spacing: 1.5px; }
.panel-title { margin: 0 !important; color: #263b2e !important; font-size: 18px !important; font-weight: 700 !important; letter-spacing: -.4px !important; }
.panel-description { margin: 5px 0 0 !important; color: #5f7065 !important; font-size: 12px !important; line-height: 1.55 !important; }
.leaf-image { margin: 0 !important; }
.leaf-image {
    border: 1px dashed #cbdacb !important;
    border-radius: 14px !important;
    background: #f7faf6 !important;
}
.leaf-image label[data-testid="block-label"] {
    border: 1px solid #dce8dc !important;
    border-radius: 8px !important;
    background: #eaf3eb !important;
    color: #355c43 !important;
}
.leaf-image [data-testid="upload-text"] { color: #596b5f !important; }
.leaf-image [data-testid="upload-icon"] { color: #39805b !important; }
.leaf-image .or { color: #738278 !important; }
.leaf-image [data-testid="source-select"] { border-top-color: #dce6dc !important; }
.leaf-image [data-testid="source-select"] button { color: #64766a !important; }
.leaf-image [data-testid="source-select"] button.selected {
    color: #286f4a !important;
    background: #e5f0e6 !important;
}
.leaf-image img { border-radius: 13px !important; }
.leaf-image .wrap { border-radius: 14px !important; }
.upload-hint { margin: 8px 0 16px !important; color: #5f7065 !important; font-size: 11px !important; line-height: 1.55 !important; }
.analyze-button { min-height: 48px !important; border-radius: 12px !important; font-size: 13px !important; font-weight: 700 !important; letter-spacing: .1px !important; box-shadow: 0 7px 16px #1f694726 !important; }
.analyze-button:hover { transform: translateY(-1px); box-shadow: 0 10px 22px #1f69472b !important; }

.result-output { min-height: 365px; }
.empty-result {
    min-height: 315px; display: flex; flex-direction: column; align-items: center;
    justify-content: center; padding: 28px; text-align: center;
    border: 1px dashed #dce5db; border-radius: 15px; background: #fafcf9;
}
.empty-result-mark { display: grid; place-items: center; width: 46px; height: 46px; margin-bottom: 17px; border-radius: 15px; background: #eaf3eb; color: #42815b; font-size: 25px; }
.empty-result-kicker { color: #65766b; font-size: 9px; font-weight: 750; letter-spacing: 1.4px; }
.empty-result h3 { margin: 9px 0 5px; color: #2c4334; font-size: 16px; font-weight: 700; }
.empty-result p { max-width: 245px; margin: 0; color: #5f7065; font-size: 12px; line-height: 1.6; }
.inline-alert { display: flex; flex-direction: column; gap: 5px; padding: 17px; border: 1px solid #f0dbd3; border-radius: 13px; background: #fff8f5; color: #824d40; font-size: 12px; line-height: 1.5; }
.inline-alert strong { color: #783e32; font-size: 13px; }

.diag-card { padding: 20px; border: 1px solid #e7ece5; border-radius: 15px; background: #fbfcfa; }
.diagnosis-topline { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.diagnosis-badge { display: inline-flex; align-items: center; gap: 7px; padding: 7px 10px; border-radius: 99px; background: color-mix(in srgb, var(--status-color) 10%, white); color: var(--status-color); font-size: 9px; font-weight: 800; letter-spacing: .8px; }
.badge-icon { display: grid; place-items: center; width: 15px; height: 15px; border: 1px solid currentColor; border-radius: 50%; font-size: 10px; line-height: 1; }
.match-label, .section-caption { color: #65766b; font-size: 9px; font-weight: 750; letter-spacing: 1.2px; }
.diag-card h2 { margin: 20px 0 3px; color: #273d2f; font-size: 26px; font-weight: 700; letter-spacing: -.8px; }
.disease-name { margin: 0; color: #66756b; font-size: 14px; }
.confidence-section { margin-top: 23px; }
.confidence-heading { display: flex; justify-content: space-between; margin-bottom: 8px; color: #596b5f; font-size: 10px; }
.confidence-heading strong { color: #31483a; font-size: 11px; }
.confidence-track { height: 7px; overflow: hidden; border-radius: 99px; background: #e9eee8; }
.confidence-track span { display: block; height: 100%; border-radius: inherit; }
.alternatives { margin-top: 23px; }
.section-caption { margin-bottom: 9px; }
.diag-list-item { display: grid; grid-template-columns: 26px minmax(0, 1fr) auto; align-items: center; gap: 8px; margin-top: 7px; padding: 10px; border: 1px solid #e8ede7; border-radius: 11px; background: #fff; color: #536258; font-size: 10px; line-height: 1.45; }
.result-rank { color: #65766b; font-size: 9px; font-weight: 750; }
.result-label { display: flex; align-items: baseline; gap: 5px; min-width: 0; }
.result-label b { color: #3a4d40; font-weight: 700; }
.result-symbol { color: #5a9a6d; font-weight: 800; }
.result-separator { color: #b6c0b8; }
.result-confidence { color: #485a4e; font-size: 10px; font-weight: 750; white-space: nowrap; }
.no-alternatives { margin: 0; color: #5f7065; font-size: 11px; }

.advice-panel { margin-top: 18px !important; }
.advice-panel .prose { max-width: 900px; color: #4f6256 !important; font-size: 13px; line-height: 1.7; }
.advice-panel .prose h3 { margin: 18px 0 8px; color: #304738 !important; font-size: 14px; font-weight: 700; }
.advice-panel .prose h3:first-child { margin-top: 0; }
.advice-panel .prose ul { padding-left: 20px; color: #4f6256 !important; }
.advice-panel .prose li, .advice-panel .prose li::marker { color: #4f6256 !important; }
.advice-panel .prose em { color: #5f7065 !important; }
.advice-panel .prose strong { color: #304738 !important; }
.advice-panel .prose p { color: #4f6256 !important; }
.app-footer { display: flex; justify-content: space-between; gap: 16px; padding: 22px 2px 4px; color: #65766b; font-size: 10px; line-height: 1.5; }

@media (max-width: 760px) {
    .gradio-container { padding: 20px 16px 14px !important; }
    .app-header { margin-bottom: 27px; }
    .brand-bar { margin-bottom: 29px; }
    .hero-title { letter-spacing: -1.4px !important; }
    .surface-card { padding: 18px !important; }
    .result-output { min-height: 0; }
    .empty-result { min-height: 240px; }
    .app-footer { flex-direction: column; }
}
"""

with gr.Blocks(title="Plant Disease Detector", fill_width=True) as demo:
    gr.HTML("""
    <div class="app-header">
      <div class="brand-bar">
        <div class="brand-mark" aria-hidden="true">✳</div>
        <div class="brand-copy">
          <span class="brand-name">Plant Health</span>
          <span class="brand-caption">FIELD DIAGNOSTICS</span>
        </div>
      </div>
      <div class="hero-eyebrow">CROP HEALTH, MADE CLEAR</div>
      <h1 class="hero-title">Know what your leaf is telling you.</h1>
      <p class="hero-description">Upload a leaf photo for a quick disease screening, then get practical guidance on what to do next.</p>
    </div>
    """)

    with gr.Row(elem_classes=["workspace-grid"]):
        with gr.Column(scale=1, min_width=350, elem_classes=["surface-card", "upload-panel"]):
            gr.HTML("""
            <div class="panel-heading">
              <div class="panel-kicker">01 / IMAGE INPUT</div>
              <h2 class="panel-title">Add a leaf photo</h2>
              <p class="panel-description">Use a clear, well-lit image with one leaf in focus.</p>
            </div>
            """)
            image_input = gr.Image(
                type="filepath",
                label="Leaf image",
                height=320,
                elem_classes=["leaf-image"],
            )
            gr.Markdown(
                "For best results, avoid heavy shadows, blur, or multiple leaves.",
                elem_classes=["upload-hint"],
            )
            btn = gr.Button("Analyze leaf", variant="primary", elem_classes=["analyze-button"])

        with gr.Column(scale=1, min_width=350, elem_classes=["surface-card", "diagnosis-panel"]):
            gr.HTML("""
            <div class="panel-heading">
              <div class="panel-kicker">02 / SCREENING RESULT</div>
              <h2 class="panel-title">Diagnosis</h2>
              <p class="panel-description">The leading match and its model confidence.</p>
            </div>
            """)
            prediction_output = gr.HTML(value=EMPTY_DIAGNOSIS_HTML, elem_classes=["result-output"])

    with gr.Column(elem_classes=["surface-card", "advice-panel"]):
        gr.HTML("""
        <div class="panel-heading">
          <div class="panel-kicker">03 / RECOMMENDED ACTION</div>
          <h2 class="panel-title">Your next steps</h2>
          <p class="panel-description">Home remedies and easy-to-follow steps to restore plant health.</p>
        </div>
        """)
        advice_output = gr.Markdown(EMPTY_ADVICE_MARKDOWN)

    btn.click(fn=diagnose, inputs=image_input, outputs=[prediction_output, advice_output])

    gr.HTML("""
    <div class="app-footer">
      <span>MobileNetV2 model · PlantVillage image classes · Groq treatment guidance</span>
    </div>
    """)

theme = gr.themes.Soft(primary_hue="green", secondary_hue="green", neutral_hue="slate")

if __name__ == "__main__":
    demo.launch(theme=theme, css=CUSTOM_CSS)