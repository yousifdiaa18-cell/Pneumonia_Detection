from pathlib import Path
import json
import os
import tempfile
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from pdf_report import generate_medical_pdf

MODEL_PATH = Path("model/best_model.keras")
METRICS_PATH = Path("model/test_metrics.json")
REPORT_PATH = Path("model/classification_report.json")

st.set_page_config(
    page_title="Pneumonia Detection AI",
    page_icon="🩺",
    layout="wide",
)

st.markdown("""
<style>
.stApp { background: #f7f9fc; }
.block-container { padding-top: 2rem; }
.hero {
    background: linear-gradient(120deg, #12345a, #247ba0);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1rem;
}
.hero h1 { color: white; margin-bottom: .25rem; }
.small-note { color: #526173; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def predict_image(model, pil_image):
    image = pil_image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    score = float(model.predict(arr, verbose=0)[0][0])
    label = "PNEUMONIA" if score >= 0.5 else "NORMAL"
    confidence = score if score >= 0.5 else 1.0 - score
    return label, confidence, score

with st.sidebar:
    st.title("🩺 Pneumonia AI")
    page = st.radio("Navigation", ["Home", "About Project", "Model Performance"])
    st.divider()
    st.caption("Educational Deep Learning Project")

st.markdown("""
<div class="hero">
  <h1>Chest X-Ray Image Analyzer</h1>
  <div>Experimental image classification & Automated Medical Reporting</div>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Educational demonstration only — not a medical diagnostic system. "
    "Do not use this result for medical decisions."
)

if page == "Home":
    st.subheader("1. Patient Information (For Medical Report)")
    p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
    with p_col1:
        patient_name = st.text_input("Patient Full Name (English)", value="Ahmed Mohamed")
    with p_col2:
        patient_age = st.number_input("Age", min_value=1, max_value=120, value=30)
    with p_col3:
        patient_gender = st.selectbox("Gender", ["Male", "Female"])

    st.subheader("2. Upload a chest X-ray image")
    uploaded = st.file_uploader("Choose JPG, JPEG, or PNG", type=["jpg", "jpeg", "png"])

    if uploaded:
        try:
            image = Image.open(uploaded).convert("RGB")
            left, right = st.columns([1.2, 1])
            with left:
                st.image(image, caption="Uploaded image", use_container_width=True)
            with right:
                st.markdown("#### Image details")
                st.write(f"Dimensions: {image.width} × {image.height}")
                st.write("Color mode: RGB")
                st.write(f"File size: {uploaded.size / 1024:.1f} KB")

            if st.button("Analyze Image & Generate Report", type="primary", use_container_width=True):
                if not MODEL_PATH.exists():
                    st.error(
                        "Trained model was not found. Run `python train.py` first "
                        "and make sure model/best_model.keras exists."
                    )
                else:
                    with st.spinner("Analyzing X-ray & preparing medical report..."):
                        model = load_model()
                        label, confidence, raw_score = predict_image(model, image)

                        # حفظ الصورة مؤقتاً لوضعها داخل ملف الـ PDF
                        temp_dir = tempfile.gettempdir()
                        temp_img_path = os.path.join(temp_dir, "temp_xray_report.jpg")
                        image.save(temp_img_path)

                        # إنشاء تقرير الـ PDF
                        pdf_file_path = generate_medical_pdf(
                            patient_name=patient_name if patient_name.strip() else "Patient",
                            patient_age=patient_age,
                            patient_gender=patient_gender,
                            image_path=temp_img_path,
                            prediction=label,
                            confidence=confidence * 100
                        )

                        with open(pdf_file_path, "rb") as f:
                            pdf_bytes = f.read()

                        # تخزين النتائج في الجلسة حتى لا تختفي عند تحميل الملف
                        st.session_state["last_analysis"] = {
                            "file_name": uploaded.name,
                            "label": label,
                            "confidence": confidence,
                            "raw_score": raw_score,
                            "pdf_bytes": pdf_bytes,
                            "pdf_name": os.path.basename(pdf_file_path)
                        }

            # عرض النتيجة وزر تحميل الـ PDF إذا تم التحليل لهذه الصورة
            if "last_analysis" in st.session_state and st.session_state["last_analysis"]["file_name"] == uploaded.name:
                res = st.session_state["last_analysis"]
                st.divider()
                st.subheader("📋 Diagnostic & Clinical Guidance")
                
                c1, c2 = st.columns(2)
                c1.metric("Predicted Class", res["label"])
                c2.metric("Model Confidence", f"{res['confidence'] * 100:.1f}%")
                st.progress(float(np.clip(res["confidence"], 0, 1)))

                # التوجيه الطبي حسب النتيجة
                if res["label"] == "PNEUMONIA":
                    st.error(
                        "**⚠️ النتيجة: اشتباه في وجود التهاب رئوي (PNEUMONIA)**\n\n"
                        "**التخصص الطبي المطلوب:** يُنصح بالتوجه فوراً إلى **طبيب أمراض صدرية وجهاز تنفسي (Pulmonologist)** "
                        "أو **طبيب باطنة** للفحص السريري، وعرض فيلم الأشعة على **طبيب أشعة تشخيصية (Radiologist)**."
                    )
                else:
                    st.success(
                        "**✅ النتيجة: الأشعة طبيعية (NORMAL) - لا توجد علامات واضحة للالتهاب الرئوي**\n\n"
                        "**التوجيه الطبي:** لا يوجد إجراء عاجل مطلوب. في حال استمرار أي أعراض (مثل السعال أو ارتفاع الحرارة)، "
                        "يُفضل مراجعة **طبيب باطنة أو ممارس عام (General Practitioner)**."
                    )

                # زر تحميل التقرير الاحترافي بصيغة PDF
                st.download_button(
                    label="📥 تحميل التقرير الطبي الرسمي (Download PDF Report)",
                    data=res["pdf_bytes"],
                    file_name=res["pdf_name"],
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True
                )

        except (UnidentifiedImageError, OSError):
            st.error("The uploaded file could not be read as an image.")

elif page == "About Project":
    st.subheader("About the project")
    st.write(
        "This educational project demonstrates binary classification of chest "
        "X-ray images into NORMAL and PNEUMONIA using transfer learning, complete with automated PDF medical reporting."
    )
    st.markdown("""
    **Technologies**
    - Python
    - TensorFlow / Keras
    - MobileNetV2 (transfer learning)
    - Streamlit & FPDF2 (Automated Medical Reports)
    - NumPy and Pillow
    """)

elif page == "Model Performance":
    st.subheader("Test-set performance")
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        cols = st.columns(min(4, len(metrics)))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name.replace("_", " ").title(), f"{value:.3f}")
    else:
        st.info("No evaluation metrics found yet. Run `python train.py` first.")

    cm_path = Path("model/confusion_matrix.png")
    curve_path = Path("model/training_history.png")
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion matrix on test set", use_container_width=True)
    if curve_path.exists():
        st.image(str(curve_path), caption="Training and validation curves", use_container_width=True)

    if REPORT_PATH.exists():
        with st.expander("View classification report"):
            st.json(json.loads(REPORT_PATH.read_text(encoding="utf-8")))

st.divider()
st.caption("Pneumonia Detection AI • Student project • Not for clinical use")
