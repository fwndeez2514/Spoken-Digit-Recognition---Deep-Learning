import os
import glob
import time
import json
import torch
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import matplotlib.pyplot as plt

import config
from preprocess import load_audio, extract_mel_spectrogram
from models import AudioCNN2D, AudioCRNN

st.set_page_config(
    page_title="Spoken Digit Recognition",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, widescreen acoustic-lab styling
st.markdown(
    """
<style>
    .block-container {
        padding-top: 3.0rem;
        padding-bottom: 2.5rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1480px;
    }
    .page-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.2rem 0;
        line-height: 1.25;
    }
    .page-subtitle {
        font-size: 0.96rem;
        color: #475569;
        margin: 0 0 1.25rem 0;
    }
    .hero-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .hero-card-active {
        background-color: #FFFFFF;
        border: 2px solid #2563EB;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08);
        height: 100%;
    }
    .card-kicker {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 0 0 0.35rem 0;
    }
    .digit-big {
        font-size: 3.1rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
        margin: 0.1rem 0 0.45rem 0;
    }
    .digit-big-blue {
        font-size: 3.1rem;
        font-weight: 700;
        color: #2563EB;
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
        margin: 0.1rem 0 0.45rem 0;
    }
    .stat-row {
        font-size: 0.9rem;
        color: #334155;
        font-variant-numeric: tabular-nums;
        margin: 0;
    }
    .match-ok {
        display: inline-block;
        margin-top: 0.55rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #15803D;
        background-color: #DCFCE7;
        border: 1px solid #86EFAC;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
    }
    .match-miss {
        display: inline-block;
        margin-top: 0.55rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #B91C1C;
        background-color: #FEE2E2;
        border: 1px solid #FCA5A5;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
    }
    .section-heading {
        font-size: 1.08rem;
        font-weight: 600;
        color: #0F172A;
        margin: 0.5rem 0 0.75rem 0;
    }
    .pipe-step {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .pipe-num {
        font-size: 0.78rem;
        font-weight: 700;
        color: #2563EB;
        margin-bottom: 0.25rem;
    }
    .pipe-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .pipe-desc {
        font-size: 0.86rem;
        color: #475569;
        line-height: 1.45;
        margin: 0;
    }
    [data-testid="stSidebar"] {
        background-color: #F1F5F9;
        border-right: 1px solid #E2E8F0;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    device = torch.device("cpu")
    loaded = {}

    cnn_path = os.path.join(config.MODELS_DIR, "best_cnn.pth")
    if os.path.exists(cnn_path):
        cnn = AudioCNN2D(num_classes=10, activation="relu")
        cnn.load_state_dict(torch.load(cnn_path, map_location=device))
        cnn.eval()
        loaded["2D-CNN"] = cnn

    crnn_path = os.path.join(config.MODELS_DIR, "best_crnn.pth")
    if os.path.exists(crnn_path):
        crnn = AudioCRNN(num_classes=10, rnn_hidden=64, num_layers=2)
        crnn.load_state_dict(torch.load(crnn_path, map_location=device))
        crnn.eval()
        loaded["CRNN (CNN + BiGRU)"] = crnn

    return loaded


@st.cache_data
def load_results():
    res_path = os.path.join(config.OUTPUT_DIR, "results.json")
    if os.path.exists(res_path):
        with open(res_path, "r") as f:
            return json.load(f)
    return None


def run_inference(model, spec_tensor):
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(spec_tensor)
        probs = torch.softmax(logits, dim=1).squeeze().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    pred_digit = int(np.argmax(probs))
    confidence = float(probs[pred_digit]) * 100.0
    return pred_digit, confidence, probs, latency_ms


def make_waveform_chart(y):
    # Downsample for snappy interactive rendering while preserving envelope shape
    step = max(1, len(y) // 1000)
    y_sub = y[::step]
    t_sub = np.linspace(0, len(y) / config.SAMPLE_RATE, len(y_sub))
    df = pd.DataFrame({"Waktu (detik)": t_sub, "Amplitudo": y_sub})

    chart = (
        alt.Chart(df)
        .mark_line(color="#2563EB", strokeWidth=1.6)
        .encode(
            x=alt.X("Waktu (detik):Q", scale=alt.Scale(domain=[0, 1.0]), title="Waktu (detik)"),
            y=alt.Y("Amplitudo:Q", scale=alt.Scale(domain=[-1.05, 1.05]), title="Amplitudo (Normalized)"),
            tooltip=[
                alt.Tooltip("Waktu (detik):Q", format=".3f"),
                alt.Tooltip("Amplitudo:Q", format=".3f"),
            ],
        )
        .properties(height=280, title="1. Bentuk Gelombang Suara (Waveform 8 kHz)")
        .configure_title(anchor="start", fontSize=14, color="#0F172A")
        .configure_axis(labelColor="#475569", titleColor="#334155", gridColor="#E2E8F0")
        .interactive()
    )
    return chart


def make_spectrogram_figure(spec):
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(spec, aspect="auto", origin="lower", cmap="magma")
    ax.set_title("2. Log-Mel Spectrogram (64 Mel Bins × 63 Time Frames)", fontsize=11, fontweight="bold", loc="left", color="#0F172A", pad=8)
    ax.set_xlabel("Time Frames (~16 ms/frame)", fontsize=9, color="#334155")
    ax.set_ylabel("Mel Frequency Bins (0–4 kHz)", fontsize=9, color="#334155")
    ax.tick_params(labelsize=8.5, colors="#475569")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.ax.tick_params(labelsize=8, colors="#475569")
    cbar.set_label("Energi Relatif (Norm)", fontsize=8.5, color="#334155")

    plt.tight_layout(pad=1.0)
    return fig


def make_prob_chart(probs, pred_digit, model_label):
    df = pd.DataFrame({
        "Digit": [str(i) for i in range(10)],
        "Probabilitas (%)": [round(float(probs[i]) * 100, 2) for i in range(10)],
        "Status": ["Prediksi Tertinggi" if i == pred_digit else "Kandidat Lain" for i in range(10)],
    })

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("Digit:N", sort=None, axis=alt.Axis(labelAngle=0, title="Digit (0–9)")),
            y=alt.Y("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 108]), title="Probabilitas (%)"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["Prediksi Tertinggi", "Kandidat Lain"], range=["#2563EB", "#CBD5E1"]),
                legend=None,
            ),
            tooltip=["Digit:N", alt.Tooltip("Probabilitas (%):Q", format=".2f")],
        )
    )

    text = bars.mark_text(align="center", baseline="bottom", dy=-4, fontSize=11, fontWeight="bold").encode(
        text=alt.condition(alt.datum["Probabilitas (%)"] >= 1.0, alt.Text("Probabilitas (%):Q", format=".1f"), alt.value(""))
    )

    return (
        (bars + text)
        .properties(height=270, title=f"Distribusi Keyakinan Model ({model_label})")
        .configure_title(anchor="start", fontSize=14, color="#0F172A")
        .configure_axis(labelColor="#334155", titleColor="#334155", gridColor="#E2E8F0")
    )


models = load_models()
results_data = load_results()

# Sidebar
with st.sidebar:
    st.markdown("### Pengaturan Demo")
    primary_model_name = st.selectbox(
        "Model Utama (untuk Grafik Probabilitas)",
        options=list(models.keys()) if models else ["Model belum dilatih"],
        index=1 if "CRNN (CNN + BiGRU)" in models else 0,
    )

    st.markdown("---")
    st.markdown("### Ringkasan Proyek")
    st.markdown(
        """
        **Spoken Digit Recognition (0–9)**  
        Dataset: FSDD (`3.000` WAV, `8 kHz`)  

        **Akurasi Test Set (`N = 450`):**  
        - SVM (RBF): **76.00%**  
        - Random Forest: **97.78%**  
        - 2D-CNN: **99.56%**  
        - CRNN (CNN + BiGRU): **100.00%**  

        **Penyusun:**  
        Fandi Putra Atmadatam (`41524010043`)  
        Teknik Informatika — UMB
        """
    )

# Header
st.markdown('<p class="page-title">Spoken Digit Recognition (0–9)</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-subtitle">Sistem Pengenalan Suara Angka Berbasis Log-Mel Spectrogram dengan Perbandingan Real-Time 2D-CNN & CRNN</p>',
    unsafe_allow_html=True,
)

tab_demo, tab_eval, tab_pipe = st.tabs(["Live Demo & Komparasi", "Evaluasi & Grafik Eksperimen", "Alur Arsitektur"])

# -------------------------------------------------------------
# TAB 1: LIVE DEMO & REAL-TIME COMPARISON
# -------------------------------------------------------------
with tab_demo:
    col_input, col_pred = st.columns([1, 1.45], gap="large")

    with col_input:
        st.markdown('<p class="section-heading">1. Sumber Input Audio</p>', unsafe_allow_html=True)
        input_mode = st.radio(
            "Metode input",
            ["Sampel Dataset (FSDD)", "Rekam Mikrofon", "Upload File (.wav)"],
            horizontal=True,
            label_visibility="collapsed",
        )

        audio_path = None
        true_digit = None

        if input_mode == "Sampel Dataset (FSDD)":
            sample_files = glob.glob(os.path.join(config.DATA_DIR, "*.wav"))
            if sample_files:
                samples_by_digit = {i: [] for i in range(10)}
                for sf in sample_files:
                    digit = int(os.path.basename(sf).split("_")[0])
                    samples_by_digit[digit].append(sf)

                c_dig, c_file = st.columns([1, 2])
                with c_dig:
                    selected_digit = st.selectbox("Digit (0–9)", list(range(10)))
                with c_file:
                    options = sorted(samples_by_digit[selected_digit])[:15]
                    selected_file = st.selectbox(
                        "File Rekaman",
                        options,
                        format_func=lambda x: os.path.basename(x),
                    )
                audio_path = selected_file
                true_digit = selected_digit
            else:
                st.warning("Folder dataset tidak ditemukan di `data/fsdd/recordings`.")

        elif input_mode == "Rekam Mikrofon":
            st.caption("Ucapkan angka 0–9 dalam Bahasa Inggris (contoh: zero, one, two) selama ~1 detik.")
            mic_audio = st.audio_input("Rekam suara")
            if mic_audio is not None:
                temp_mic_path = os.path.join(config.OUTPUT_DIR, "temp_mic.wav")
                with open(temp_mic_path, "wb") as f:
                    f.write(mic_audio.getbuffer())
                audio_path = temp_mic_path

        else:
            uploaded_file = st.file_uploader("Upload file .wav (durasi 1–2 detik)", type=["wav"])
            if uploaded_file is not None:
                temp_path = os.path.join(config.OUTPUT_DIR, "temp_upload.wav")
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                audio_path = temp_path

        if audio_path:
            st.markdown("**Pemutar Audio**")
            st.audio(audio_path, format="audio/wav")

            y = load_audio(audio_path)
            spec = extract_mel_spectrogram(y)
            spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            # Signal telemetry metrics
            rms_energy = float(np.sqrt(np.mean(y ** 2)))
            st.markdown("**Telemetri Sinyal Audio**")
            t1, t2, t3 = st.columns(3)
            t1.metric("Sample Rate", f"{config.SAMPLE_RATE} Hz")
            t2.metric("Matriks Input", f"{spec.shape[0]}×{spec.shape[1]}")
            t3.metric("RMS Energy", f"{rms_energy:.3f}")

    with col_pred:
        st.markdown('<p class="section-heading">2. Prediksi Real-Time (2D-CNN vs CRNN)</p>', unsafe_allow_html=True)
        if audio_path and models:
            # Run inference on all loaded models simultaneously for live comparison
            preds_map = {}
            for m_name, m_obj in models.items():
                preds_map[m_name] = run_inference(m_obj, spec_tensor)

            cols_m = st.columns(len(preds_map), gap="medium")
            for idx, (m_name, (p_digit, conf, probs, lat_ms)) in enumerate(preds_map.items()):
                is_primary = (m_name == primary_model_name)
                card_cls = "hero-card-active" if is_primary else "hero-card"
                digit_cls = "digit-big-blue" if is_primary else "digit-big"
                badge = ""
                if true_digit is not None:
                    if p_digit == true_digit:
                        badge = f'<span class="match-ok">Sesuai label: {true_digit}</span>'
                    else:
                        badge = f'<span class="match-miss">Label asli: {true_digit}</span>'

                with cols_m[idx]:
                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                            <p class="card-kicker">{m_name}</p>
                            <p class="{digit_cls}">Digit {p_digit}</p>
                            <p class="stat-row">Confidence: <strong>{conf:.2f}%</strong> &nbsp;|&nbsp; Waktu: <strong>{lat_ms:.1f} ms</strong></p>
                            {badge}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.write("")
            if primary_model_name in preds_map:
                p_digit, _, p_probs, _ = preds_map[primary_model_name]
                prob_chart = make_prob_chart(p_probs, p_digit, primary_model_name)
                st.altair_chart(prob_chart, use_container_width=True)
        elif not models:
            st.warning("Bobot model belum ditemukan di `outputs/models/`. Jalankan `python train.py` terlebih dahulu.")
        else:
            st.info("Pilih sampel audio, rekam lewat mikrofon, atau upload file .wav di sebelah kiri untuk melihat perbandingan prediksi.")

    # Full-width Visual Signal Inspector (BIG & INTERACTIVE)
    if audio_path:
        st.markdown("---")
        st.markdown('<p class="section-heading">3. Inspeksi Sinyal Audio & Spektrogram (Full-Width)</p>', unsafe_allow_html=True)
        v1, v2 = st.columns([1, 1.15], gap="large")
        with v1:
            wf_chart = make_waveform_chart(y)
            st.altair_chart(wf_chart, use_container_width=True)
        with v2:
            spec_fig = make_spectrogram_figure(spec)
            st.pyplot(spec_fig, use_container_width=True)
            plt.close(spec_fig)

# -------------------------------------------------------------
# TAB 2: EVALUASI & GRAFIK EKSPERIMEN (FULL-WIDTH INTERACTIVE)
# -------------------------------------------------------------
with tab_eval:
    st.markdown('<p class="section-heading">Benchmark Akurasi pada Data Uji Independen (Test Set N = 450)</p>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("SVM (RBF, MFCC)", "76.00%", "Baseline")
    m2.metric("Random Forest", "97.78%", "+21.78% vs SVM")
    m3.metric("2D-CNN (Log-Mel)", "99.56%", "+23.56% vs SVM")
    m4.metric("CRNN (CNN + BiGRU)", "100.00%", "Terbaik")

    st.markdown("---")

    if results_data:
        # Interactive Model Comparison Chart
        comp_df = pd.DataFrame({
            "Model": ["SVM (RBF)", "Random Forest", "2D-CNN", "CRNN (CNN + BiGRU)"],
            "Akurasi (%)": [
                results_data["ml_baseline"]["svm_acc"] * 100,
                results_data["ml_baseline"]["rf_acc"] * 100,
                results_data["cnn"]["test_acc"] * 100,
                results_data["crnn"]["test_acc"] * 100,
            ],
            "Kategori": ["ML Klasik", "ML Klasik", "Deep Learning", "Deep Learning"],
        })
        comp_bars = (
            alt.Chart(comp_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=56)
            .encode(
                x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Akurasi (%):Q", scale=alt.Scale(domain=[0, 110])),
                color=alt.Color("Kategori:N", scale=alt.Scale(domain=["ML Klasik", "Deep Learning"], range=["#94A3B8", "#2563EB"])),
                tooltip=["Model:N", "Kategori:N", alt.Tooltip("Akurasi (%):Q", format=".2f")],
            )
        )
        comp_txt = comp_bars.mark_text(dy=-6, fontSize=12, fontWeight="bold").encode(
            text=alt.Text("Akurasi (%):Q", format=".2f")
        )
        st.altair_chart(
            (comp_bars + comp_txt)
            .properties(height=340, title="Perbandingan Performa: Machine Learning Klasik vs Deep Learning")
            .configure_title(anchor="start", fontSize=15, color="#0F172A"),
            use_container_width=True,
        )

        st.markdown("---")

        # Interactive Training vs Validation Loss Curves (2D-CNN & CRNN)
        c_curve1, c_curve2 = st.columns(2, gap="large")
        with c_curve1:
            cnn_hist = results_data["cnn"]["history"]
            ep_cnn = list(range(1, len(cnn_hist["train_loss"]) + 1))
            df_cnn = pd.DataFrame({
                "Epoch": ep_cnn + ep_cnn,
                "Loss": cnn_hist["train_loss"] + cnn_hist["val_loss"],
                "Kurva": ["Training Loss"] * len(ep_cnn) + ["Validation Loss"] * len(ep_cnn),
            })
            ch_cnn = (
                alt.Chart(df_cnn)
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=5)),
                    y=alt.Y("Loss:Q", title="Cross-Entropy Loss"),
                    color=alt.Color("Kurva:N", scale=alt.Scale(domain=["Training Loss", "Validation Loss"], range=["#2563EB", "#EA580C"])),
                    tooltip=["Epoch:Q", "Kurva:N", alt.Tooltip("Loss:Q", format=".4f")],
                )
                .properties(height=340, title="Kurva Loss 2D-CNN (Train vs Validation)")
                .configure_title(anchor="start", fontSize=15, color="#0F172A")
                .interactive()
            )
            st.altair_chart(ch_cnn, use_container_width=True)

        with c_curve2:
            crnn_hist = results_data["crnn"]["history"]
            ep_crnn = list(range(1, len(crnn_hist["train_loss"]) + 1))
            df_crnn = pd.DataFrame({
                "Epoch": ep_crnn + ep_crnn,
                "Akurasi (%)": [a * 100 for a in crnn_hist["train_acc"]] + [a * 100 for a in crnn_hist["val_acc"]],
                "Kurva": ["Training Acc"] * len(ep_crnn) + ["Validation Acc"] * len(ep_crnn),
            })
            ch_crnn = (
                alt.Chart(df_crnn)
                .mark_line(point=True, strokeWidth=2.5)
                .encode(
                    x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=5)),
                    y=alt.Y("Akurasi (%):Q", scale=alt.Scale(domain=[50, 102]), title="Akurasi (%)"),
                    color=alt.Color("Kurva:N", scale=alt.Scale(domain=["Training Acc", "Validation Acc"], range=["#2563EB", "#16A34A"])),
                    tooltip=["Epoch:Q", "Kurva:N", alt.Tooltip("Akurasi (%):Q", format=".2f")],
                )
                .properties(height=340, title="Kurva Akurasi CRNN (Train vs Validation)")
                .configure_title(anchor="start", fontSize=15, color="#0F172A")
                .interactive()
            )
            st.altair_chart(ch_crnn, use_container_width=True)

        st.markdown("---")

    # Large High-Res Confusion Matrix & Activation Ablation
    c_fig1, c_fig2 = st.columns(2, gap="large")
    with c_fig1:
        cm_file = os.path.join(config.FIGURES_DIR, "confusion_matrix_cnn.png")
        if os.path.exists(cm_file):
            st.image(cm_file, caption="Confusion Matrix 10×10 (2D-CNN pada Test Set N = 450)", use_container_width=True)
    with c_fig2:
        act_file = os.path.join(config.FIGURES_DIR, "activation_comparison.png")
        if os.path.exists(act_file):
            st.image(act_file, caption="Studi Ablasi Fungsi Aktivasi: ReLU vs LeakyReLU vs Tanh", use_container_width=True)

# -------------------------------------------------------------
# TAB 3: ALUR ARSITEKTUR
# -------------------------------------------------------------
with tab_pipe:
    st.markdown('<p class="section-heading">Alur Pemrosesan Audio ke Prediksi Digit (End-to-End Pipeline)</p>', unsafe_allow_html=True)
    s1, s2, s3, s4, s5 = st.columns(5, gap="medium")

    with s1:
        st.markdown(
            """
            <div class="pipe-step">
                <p class="pipe-num">TAHAP 1</p>
                <p class="pipe-title">Audio Mentah (.wav)</p>
                <p class="pipe-desc">Sinyal suara 8.000 Hz dipotong bagian heningnya (trimming), lalu disamakan durasinya tepat 1 detik (8.000 sample).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="pipe-step">
                <p class="pipe-num">TAHAP 2</p>
                <p class="pipe-title">Log-Mel Spectrogram</p>
                <p class="pipe-desc">Sinyal 1D diubah jadi matriks 2D ukuran <b>64 × 63</b> (N_FFT=512, Hop=128, 64 Mel bins) seperti foto frekuensi suara.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="pipe-step">
                <p class="pipe-num">TAHAP 3</p>
                <p class="pipe-title">SpecAugment</p>
                <p class="pipe-desc">Saat training, sebagian blok waktu & frekuensi ditutup acak agar model tahan variasi dan tidak menghafal data bersih.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            """
            <div class="pipe-step">
                <p class="pipe-num">TAHAP 4</p>
                <p class="pipe-title">2D-CNN / CRNN</p>
                <p class="pipe-desc">CNN membaca pola frekuensi lokal, sedangkan CRNN menambah 2 layer Bidirectional GRU untuk menangkap alur waktu fonem.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s5:
        st.markdown(
            """
            <div class="pipe-step">
                <p class="pipe-num">TAHAP 5</p>
                <p class="pipe-title">Softmax (0–9)</p>
                <p class="pipe-desc">Mengubah skor akhir menjadi probabilitas 10 kelas digit (0 sampai 9) untuk menentukan angka prediksi dan confidence.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("---")
    st.markdown('<p class="section-heading">Mengapa Dijalankan Lokal, Bukan Google Colab?</p>', unsafe_allow_html=True)
    st.markdown(
        """
        1. **Akses Mikrofon Langsung Tanpa Delay:** Demo web ini memakai fitur rekam mikrofon langsung di browser. Di Google Colab, akses mikrofon sering terkendala sandbox browser dan membutuhkan *tunneling* pihak ketiga yang rawan putus saat presentasi.
        2. **Dataset Ringan & Training Cepat:** Dataset FSDD berukuran sekitar 30 MB (3.000 file audio pendek 1 detik), sehingga proses training 25 epoch berjalan stabil di CPU laptop lokal tanpa risiko *timeout* runtime gratis Colab.
        3. **Arsitektur Kode Modular:** Memisahkan `preprocess.py`, `dataset.py`, `models.py`, `train.py`, dan `app.py` jauh lebih rapi untuk pengembangan aplikasi web dibandingkan menyatukan semuanya dalam satu file notebook `.ipynb`.
        """
    )
