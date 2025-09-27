import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.densenet import preprocess_input
from fpdf import FPDF
import io
import datetime
from tensorflow.keras.mixed_precision import Policy

# ================= Load Keras Model =================
def load_keras_model(path):
    """
    Load model Keras (.h5) dengan aman tanpa compile.
    Fix DTypePolicy agar kompatibel dengan model TF >=2.12
    """
    return load_model(path, custom_objects={"DTypePolicy": Policy}, compile=False)

# ================= Klasifikasi Gambar =================
def classify(image, model, class_names):
    """
    Klasifikasi satu gambar daun.
    image: PIL Image
    model: model keras
    class_names: list label kelas
    """
    img = image.resize((224, 224))
    img_array = np.array(img).astype(np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    class_index = np.argmax(preds[0])
    confidence = preds[0][class_index]
    return class_names[class_index], confidence

# ================= Generate PDF =================
def generate_pdf(image, class_name, confidence_score, info=None):
    """
    Generate PDF laporan klasifikasi daun.
    Semua dilakukan di memory, tidak menulis file.
    """
    pdf = FPDF()
    pdf.add_page()

    # Judul
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Laporan Klasifikasi Daun Tanaman Obat", ln=True, align='C')
    pdf.ln(10)

    # Info klasifikasi
    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"Hasil klasifikasi: {class_name}", ln=True)
    pdf.cell(0, 10, f"Kepercayaan model: {confidence_score*100:.2f}%", ln=True)
    pdf.cell(0, 10, f"Tanggal: {datetime.datetime.now().strftime('%d-%m-%Y %H:%M:%S')}", ln=True)

    if info:
        pdf.ln(5)
        pdf.multi_cell(0, 10, f"Kandungan utama: {info['kandungan']}")
        pdf.multi_cell(0, 10, f"Kegunaan tradisional: {info['kegunaan']}")

    pdf.ln(10)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Gambar Daun:", ln=True)

    # Tambahkan gambar dari memory
    img_buffer = io.BytesIO()
    image.save(img_buffer, format='PNG')
    img_buffer.seek(0)
    pdf.image(img_buffer, x=40, w=120)

    # Export ke byte stream
    pdf_output = io.BytesIO()
    pdf.output(pdf_output)
    pdf_output.seek(0)
    return pdf_output
