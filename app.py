import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

st.set_page_config(
    page_title="Prediksi Keselamatan Titanic",
    page_icon="🚢",
    layout="wide"
)

st.markdown("""
<style>
.hero-banner {
    background: linear-gradient(90deg, #e13b72 0%, #8e36c9 100%);
    padding: 28px 32px;
    border-radius: 14px;
    color: white;
    margin-bottom: 20px;
}
.hero-banner h1 {
    margin: 0 0 8px 0;
    font-size: 2.1rem;
    font-weight: 800;
    color: white;
}
.hero-banner p {
    margin: 0;
    font-size: 1rem;
    opacity: 0.92;
}
.kpi-card {
    background-color: #1c1c21;
    border-left: 4px solid #e13b72;
    padding: 16px 20px;
    border-radius: 10px;
    margin-bottom: 16px;
}
.kpi-label {
    font-size: 0.85rem;
    color: #b0b3b8;
    margin-bottom: 4px;
}
.kpi-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #ffffff;
}
.info-card {
    background-color: #1c1c21;
    border-left: 4px solid #e13b72;
    padding: 18px 20px;
    border-radius: 10px;
    height: 100%;
    margin-bottom: 16px;
}
.info-card h4 {
    color: #e13b72;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 0 8px 0;
}
.info-card p {
    color: #e4e6eb;
    font-size: 0.95rem;
    line-height: 1.5;
    margin: 0;
}
.callout-box {
    background-color: #241920;
    border-left: 4px solid #e13b72;
    padding: 16px 20px;
    border-radius: 8px;
    margin-top: 16px;
}
.sidebar-section {
    font-size: 0.78rem;
    font-weight: 700;
    color: #9e9ea7;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 14px;
    margin-bottom: 4px;
}
.sidebar-footer {
    font-size: 0.8rem;
    color: #b0b3b8;
    line-height: 1.5;
    margin-top: 20px;
    padding-top: 12px;
    border-top: 1px solid #333;
}
</style>
""", unsafe_allow_html=True)

NAMA_PENYUSUN = "Muhammad Ar Raafi Imaduddin"
NAMA_PENYUSUN = "Alzira Putra Pratama"
NIM_PENYUSUN = "241011401009"
NIM_PENYUSUN = "241011401029"
KELAS = "05TPLE013"

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

def preprocess_data(data, has_target=True):
    cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    if has_target:
        d = data[cols + ['Survived']].copy()
    else:
        d = data[cols].copy()
    d['Age'] = d['Age'].fillna(28.0)
    d['Embarked'] = d['Embarked'].fillna('S')
    d['Fare'] = d['Fare'].fillna(14.4542)
    d['Sex'] = d['Sex'].map({'male': 0, 'female': 1}).fillna(0).astype(int)
    d['Embarked'] = d['Embarked'].map({'S': 0, 'C': 1, 'Q': 2}).fillna(0).astype(int)
    return d

@st.cache_resource
def train_all_models(data):
    df_clean = preprocess_data(data, has_target=True)
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    X = df_clean[features]
    y = df_clean['Survived']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(criterion="entropy", random_state=42),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42)),
        "Naive Bayes": GaussianNB()
    }

    trained = {}
    results = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        trained[name] = clf
        results.append({
            "Algoritma": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred)
        })

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
    return trained, results_df, X_train, X_test, y_train, y_test

df = load_data()
trained_models, results_df, X_train, X_test, y_train, y_test = train_all_models(df)
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

st.sidebar.markdown('<div class="sidebar-section">Pengantar</div>', unsafe_allow_html=True)
nav_options = [
    "🏠 Beranda",
    "📘 Tentang Dataset",
    "📊 Eksplorasi Data (EDA)",
    "⚙️ Preprocessing",
    "📈 Modelling & Evaluasi",
    "🧍 Prediksi Satu Penumpang",
    "📄 Prediksi Massal (CSV)",
    "✅ Kesimpulan & Saran"
]
menu = st.sidebar.radio("Navigasi", nav_options, label_visibility="collapsed")

st.sidebar.markdown(f"""
<div class="sidebar-footer">
<strong>Tugas Machine Learning</strong><br>
Prediksi Keselamatan Titanic<br>
Kelas 05TPLE013<br><br>
<strong>Disusun oleh:</strong><br>
Muhammad Ar Raafi Imaduddin<br>
(241011401009)
Alzira Putra Pratama
(241011401029)
</div>
""", unsafe_allow_html=True)

if menu == "🏠 Beranda":
    st.markdown("""
    <div class="hero-banner">
        <h1>Prediksi Keselamatan Penumpang Titanic</h1>
        <p>EDA, Preprocessing, Perbandingan Model, dan Evaluasi pada dataset Titanic: Machine Learning from Disaster (Kaggle)</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(f"Disusun oleh: **{NAMA_PENYUSUN}** ({NIM_PENYUSUN}) • Kelas **{KELAS}**")

    total = len(df)
    survived = int(df['Survived'].sum())
    not_survived = total - survived
    ratio = f"{not_survived / survived:.2f} : 1"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Sampel Penumpang</div><div class="kpi-value">{total}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Fitur Model</div><div class="kpi-value">{len(features)}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Missing Value</div><div class="kpi-value">{int(df.isnull().sum().sum())}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-label">Rasio Tidak Selamat : Selamat</div><div class="kpi-value">{ratio}</div></div>', unsafe_allow_html=True)

    st.subheader("Tentang proyek")
    st.write(
        "Website ini merangkum seluruh pengerjaan **Machine Learning** pada dataset **Titanic** (`train.csv`): "
        "dari pengenalan data, eksplorasi data (EDA), pembersihan data (*preprocessing*), perbandingan empat algoritma klasifikasi "
        "(**Random Forest, Decision Tree, SVM, dan Naive Bayes**), hingga evaluasi metrik dan simulasi prediksi. "
        "Seluruh angka dan grafik dihitung langsung dari `train.csv`."
    )

    st.markdown("""
    <div class="callout-box">
        <strong style="color:#e13b72;">MASALAH UTAMA</strong><br>
        Dalam analisis bencana Titanic, jumlah penumpang yang tidak selamat lebih banyak daripada yang selamat.
        Model perlu mampu memprediksi probabilitas keselamatan secara akurat berdasarkan profil penumpang seperti jenis kelamin, kelas tiket, usia, dan harga tiket.
    </div>
    """, unsafe_allow_html=True)

elif menu == "📘 Tentang Dataset":
    st.title("Tentang Dataset")
    st.caption("Titanic: Machine Learning from Disaster — Kaggle")

    t1, t2, t3, t4 = st.tabs(["Latar belakang", "Struktur fitur", "Data mentah", "Distribusi target"])

    with t1:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="info-card">
                <h4>Latar Belakang</h4>
                <p>Tenggelamnya RMS Titanic pada 15 April 1912 menjadi salah satu tragedi maritim paling terkenal. Dataset ini berisi catatan demografi dan tiket 891 penumpang untuk memprediksi keselamatan.</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="info-card">
                <h4>Masalah</h4>
                <p>Menentukan apakah seorang penumpang selamat (1) atau tidak selamat (0) dari fitur-fitur yang memiliki nilai kosong (missing value) dan kombinasi tipe data numerik serta kategorikal.</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="info-card">
                <h4>Tujuan</h4>
                <p>Membandingkan 4 algoritma klasifikasi pada data yang sudah dibersihkan, lalu mengevaluasi performanya menggunakan Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix.</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("**Pertanyaan utama:** algoritma mana yang paling akurat dan seimbang dalam memprediksi keselamatan penumpang Titanic?")

    with t2:
        info_df = pd.DataFrame({
            "Kolom": df.columns,
            "Tipe Data": df.dtypes.astype(str).values,
            "Missing Value": df.isnull().sum().values,
            "Keterangan": [
                "ID unik penumpang", "Target (0 = Tidak Selamat, 1 = Selamat)",
                "Kelas tiket (1 = VIP, 2 = Menengah, 3 = Ekonomi)", "Nama lengkap penumpang",
                "Jenis kelamin (male / female)", "Usia dalam tahun",
                "Jumlah saudara / pasangan di kapal", "Jumlah orang tua / anak di kapal",
                "Nomor tiket", "Harga tiket", "Nomor kabin",
                "Pelabuhan keberangkatan (S, C, Q)"
            ]
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    with t3:
        st.dataframe(df, use_container_width=True)

    with t4:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x='Survived', palette=['#e13b72', '#4caf50'], ax=ax)
        ax.set_xticklabels(['Tidak Selamat (0)', 'Selamat (1)'])
        ax.set_title("Distribusi Kelas Target (Survived)")
        st.pyplot(fig)

elif menu == "📊 Eksplorasi Data (EDA)":
    st.title("Eksplorasi Data (EDA)")
    st.caption("Analisis distribusi dan pola keselamatan pada dataset Titanic")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    with c2:
        st.subheader("Missing Values")
        mv = df.isnull().sum().reset_index()
        mv.columns = ["Kolom", "Jumlah Kosong"]
        st.dataframe(mv[mv["Jumlah Kosong"] > 0], use_container_width=True, hide_index=True)

    st.divider()
    g1, g2 = st.columns(2)
    with g1:
        fig1, ax1 = plt.subplots()
        sns.countplot(data=df, x='Sex', hue='Survived', palette=['#e13b72', '#4caf50'], ax=ax1)
        ax1.set_title("Keselamatan Berdasarkan Jenis Kelamin")
        ax1.legend(title='Status', labels=['Tidak Selamat', 'Selamat'])
        st.pyplot(fig1)
    with g2:
        fig2, ax2 = plt.subplots()
        sns.countplot(data=df, x='Pclass', hue='Survived', palette=['#e13b72', '#4caf50'], ax=ax2)
        ax2.set_title("Keselamatan Berdasarkan Kelas Tiket")
        ax2.legend(title='Status', labels=['Tidak Selamat', 'Selamat'])
        st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(10, 4))
    sns.histplot(data=df, x='Age', hue='Survived', kde=True, bins=30, palette=['#e13b72', '#4caf50'], ax=ax3)
    ax3.set_title("Distribusi Usia terhadap Keselamatan")
    st.pyplot(fig3)

elif menu == "⚙️ Preprocessing":
    st.title("Preprocessing Data")
    st.caption("Tahapan pembersihan dan transformasi data sebelum pemodelan")

    st.markdown("""
    1. **Seleksi Fitur:** Memilih 7 fitur relevan (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`) dan membuang `PassengerId`, `Name`, `Ticket`, `Cabin`.
    2. **Handling Missing Value:** Mengisi `Age` dengan median (`28.0`), `Embarked` dengan modus (`S`), dan `Fare` dengan median (`14.4542`).
    3. **Encoding Kategorikal:** Mengubah `Sex` (`male → 0`, `female → 1`) dan `Embarked` (`S → 0`, `C → 1`, `Q → 2`).
    4. **Split Data:** Membagi dataset menjadi **80% data training** (`712` baris) dan **20% data testing** (`179` baris) dengan `random_state=42`.
    """)

    df_clean = preprocess_data(df, has_target=True)
    st.subheader("Hasil Data Setelah Preprocessing")
    st.dataframe(df_clean.head(10), use_container_width=True)

    c1, c2 = st.columns(2)
    c1.success(f"Total missing value setelah dibersihkan: **{df_clean.isnull().sum().sum()}**")
    c2.info(f"Ukuran split: **X_train {X_train.shape}** | **X_test {X_test.shape}**")

elif menu == "📈 Modelling & Evaluasi":
    st.title("Modelling & Evaluasi")
    st.caption("Perbandingan 4 algoritma klasifikasi sesuai panduan referensi Bab 3–7")

    st.subheader("1. Tabel Perbandingan Performa Model")
    styled_df = results_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        styled_df[col] = styled_df[col].map(lambda x: f"{x:.2%}")
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    fig_cmp, ax_cmp = plt.subplots(figsize=(9, 3.8))
    sns.barplot(data=results_df, x="Algoritma", y="Accuracy", palette="magma", ax=ax_cmp)
    ax_cmp.set_ylim(0.6, 1.0)
    ax_cmp.set_title("Perbandingan Akurasi Antar Algoritma")
    for p in ax_cmp.patches:
        ax_cmp.annotate(f"{p.get_height():.2%}", (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
    st.pyplot(fig_cmp)

    st.divider()
    st.subheader("2. Detail Evaluasi per Algoritma")
    selected_algo = st.selectbox("Pilih Algoritma untuk dilihat detailnya:", list(trained_models.keys()))
    clf = trained_models[selected_algo]
    y_pred = clf.predict(X_test)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred):.2%}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred):.2%}")
    m4.metric("F1-Score", f"{f1_score(y_test, y_pred):.2%}")

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Confusion Matrix**")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                    xticklabels=['Tidak Selamat', 'Selamat'],
                    yticklabels=['Tidak Selamat', 'Selamat'])
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Aktual")
        st.pyplot(fig_cm)
    with c2:
        st.write("**Classification Report**")
        rep = classification_report(y_test, y_pred, target_names=['Tidak Selamat', 'Selamat'], output_dict=True)
        st.dataframe(pd.DataFrame(rep).transpose(), use_container_width=True)

elif menu == "🧍 Prediksi Satu Penumpang":
    st.title("Prediksi Satu Penumpang")
    st.caption("Masukkan profil penumpang untuk memprediksi probabilitas keselamatan")

    selected_model_name = st.selectbox("Pilih Algoritma Model:", list(trained_models.keys()), index=0)
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Kelas Tiket (Pclass)", [1, 2, 3], format_func=lambda x: f"Kelas {x} ({'VIP' if x==1 else 'Menengah' if x==2 else 'Ekonomi'})")
        sex = st.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        age = st.slider("Usia (Tahun)", 0, 100, 25)
        embarked = st.selectbox("Pelabuhan Keberangkatan", ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])
    with col2:
        sibsp = st.number_input("Jumlah Saudara / Pasangan (SibSp)", min_value=0, max_value=8, value=0)
        parch = st.number_input("Jumlah Orang Tua / Anak (Parch)", min_value=0, max_value=6, value=0)
        fare = st.number_input("Harga Tiket (Fare)", min_value=0.0, max_value=600.0, value=32.2, step=1.0)

    if st.button("Prediksi Keselamatan", type="primary"):
        sex_num = 0 if sex == "Laki-laki" else 1
        emb_num = 0 if "Southampton" in embarked else (1 if "Cherbourg" in embarked else 2)
        inp = pd.DataFrame([[pclass, sex_num, age, sibsp, parch, fare, emb_num]], columns=features)
        clf = trained_models[selected_model_name]
        pred = clf.predict(inp)[0]
        proba = clf.predict_proba(inp)[0]

        st.divider()
        if pred == 1:
            st.success(f"### ✅ Hasil Prediksi ({selected_model_name}): **SELAMAT (Survived)**")
        else:
            st.error(f"### ❌ Hasil Prediksi ({selected_model_name}): **TIDAK SELAMAT (Not Survived)**")
        st.write(f"Probabilitas Selamat: **{proba[1]:.2%}** | Tidak Selamat: **{proba[0]:.2%}**")

elif menu == "📄 Prediksi Massal (CSV)":
    st.title("Prediksi Massal (CSV)")
    st.caption("Unggah file CSV berisi data penumpang (misal `test.csv` dari Kaggle)")

    selected_model_name = st.selectbox("Pilih Algoritma Model:", list(trained_models.keys()), index=0)
    uploaded = st.file_uploader("Upload file CSV", type=["csv"])

    if uploaded is not None:
        raw_upload = pd.read_csv(uploaded)
        st.write("Pratinjau Data yang Diunggah:", raw_upload.head())

        if all(c in raw_upload.columns for c in features):
            proc = preprocess_data(raw_upload, has_target=False)
            clf = trained_models[selected_model_name]
            preds = clf.predict(proc)
            probs = clf.predict_proba(proc)[:, 1]

            out = raw_upload.copy()
            out['Prediksi_Survived'] = preds
            out['Status_Prediksi'] = np.where(preds == 1, "Selamat", "Tidak Selamat")
            out['Probabilitas_Selamat'] = (probs * 100).round(2)

            st.subheader("Hasil Prediksi Massal")
            st.dataframe(out.head(20), use_container_width=True)

            csv_bytes = out.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Download Hasil Prediksi (CSV)",
                data=csv_bytes,
                file_name="hasil_prediksi_titanic.csv",
                mime="text/csv"
            )
        else:
            st.error(f"File CSV harus memiliki kolom: {', '.join(features)}")

else:
    st.title("Kesimpulan & Saran")
    best_model = results_df.iloc[0]

    st.markdown(f"""
    <div class="info-card">
        <h4>Kesimpulan Utama</h4>
        <p>Berdasarkan hasil pengujian pada 20% data testing (179 penumpang), algoritma terbaik adalah <strong>{best_model['Algoritma']}</strong> dengan akurasi <strong>{best_model['Accuracy']:.2%}</strong>, Precision <strong>{best_model['Precision']:.2%}</strong>, Recall <strong>{best_model['Recall']:.2%}</strong>, dan F1-Score <strong>{best_model['F1-Score']:.2%}</strong>. Faktor paling berpengaruh terhadap keselamatan adalah jenis kelamin (perempuan lebih banyak selamat), kelas tiket (Kelas 1 lebih tinggi), dan usia.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Saran Pengembangan")
    st.markdown("""
    - Menambahkan *feature engineering* seperti ukuran keluarga (`FamilySize = SibSp + Parch + 1`) dan gelar dari nama penumpang (`Title`).
    - Melakukan *hyperparameter tuning* menggunakan `GridSearchCV` atau `RandomizedSearchCV` untuk meningkatkan skor F1 dan ROC-AUC.
    - Menambahkan visualisasi *feature importance* untuk menjelaskan kontribusi setiap fitur secara kuantitatif.
    """)
