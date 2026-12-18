import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

st.set_page_config(page_title="Prediksi Keselamatan Titanic", page_icon="🚢", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    return df

def preprocess_data(data):
    d = data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Survived']].copy()
    d['Age'] = d['Age'].fillna(d['Age'].median())
    d['Embarked'] = d['Embarked'].fillna(d['Embarked'].mode()[0])
    d['Fare'] = d['Fare'].fillna(d['Fare'].median())
    d['Sex'] = d['Sex'].map({'male': 0, 'female': 1})
    d['Embarked'] = d['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    return d

@st.cache_resource
def load_model(data):
    df_clean = preprocess_data(data)
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    X = df_clean[features]
    y = df_clean['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    m = RandomForestClassifier(n_estimators=100, random_state=42)
    m.fit(X_train, y_train)
    return m

df = load_data()
model = load_model(df)

def preprocess_data(data):
    d = data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Survived']].copy()
    d['Age'] = d['Age'].fillna(d['Age'].median())
    d['Embarked'] = d['Embarked'].fillna(d['Embarked'].mode()[0])
    d['Fare'] = d['Fare'].fillna(d['Fare'].median())
    d['Sex'] = d['Sex'].map({'male': 0, 'female': 1})
    d['Embarked'] = d['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    return d

st.sidebar.title("Navigasi")
menu = st.sidebar.selectbox(
    "Pilih Halaman:",
    ["Halaman Utama (Prediksi)", "EDA & Visualisasi Data", "Evaluasi & Metric Model", "Tentang Proyek"]
)

if menu == "Halaman Utama (Prediksi)":
    st.title("🚢 Prediksi Keselamatan Penumpang Titanic")
    st.write("Aplikasi Web Machine Learning menggunakan algoritma **Random Forest** untuk memprediksi apakah seorang penumpang selamat atau tidak.")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Kelas Tiket (Pclass)", [1, 2, 3], format_func=lambda x: f"Kelas {x} ({'VIP' if x==1 else 'Menengah' if x==2 else 'Ekonomi'})")
        sex = st.radio("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        age = st.slider("Usia (Tahun)", 0, 100, 25)
        embarked = st.selectbox("Pelabuhan Keberangkatan", ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])

    with col2:
        sibsp = st.number_input("Jumlah Saudara / Pasangan di Kapal (SibSp)", min_value=0, max_value=10, value=0)
        parch = st.number_input("Jumlah Orang Tua / Anak di Kapal (Parch)", min_value=0, max_value=10, value=0)
        fare = st.number_input("Harga Tiket (Fare)", min_value=0.0, max_value=600.0, value=32.2, step=1.0)

    sex_num = 0 if sex == "Laki-laki" else 1
    embarked_num = 0 if "Southampton" in embarked else (1 if "Cherbourg" in embarked else 2)

    if st.button("Prediksi Keselamatan", type="primary"):
        input_data = pd.DataFrame([[pclass, sex_num, age, sibsp, parch, fare, embarked_num]],
                                  columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'])
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        st.divider()
        if prediction == 1:
            st.success(f"### ✅ Hasil Prediksi: **SELAMAT (Survived)**")
            st.write(f"Probabilitas Selamat: **{probability[1]:.2%}** | Tidak Selamat: **{probability[0]:.2%}**")
        else:
            st.error(f"### ❌ Hasil Prediksi: **TIDAK SELAMAT (Not Survived)**")
            st.write(f"Probabilitas Tidak Selamat: **{probability[0]:.2%}** | Selamat: **{probability[1]:.2%}**")

elif menu == "EDA & Visualisasi Data":
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.write("Eksplorasi standar dataset **Titanic** sebelum proses pemodelan.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Penumpang", len(df))
    col2.metric("Selamat", df['Survived'].sum())
    col3.metric("Tidak Selamat", len(df) - df['Survived'].sum())
    col4.metric("Tingkat Keselamatan", f"{df['Survived'].mean():.1%}")

    st.subheader("1. Pratinjau Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("2. Missing Values")
        missing = df.isnull().sum().reset_index()
        missing.columns = ['Kolom', 'Jumlah Kosong']
        st.dataframe(missing[missing['Jumlah Kosong'] > 0], use_container_width=True)

    with col_b:
        st.subheader("3. Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)

    st.divider()
    st.subheader("4. Visualisasi Distribusi Keselamatan")
    fig_col1, fig_col2 = st.columns(2)

    with fig_col1:
        fig1, ax1 = plt.subplots()
        sns.countplot(data=df, x='Sex', hue='Survived', ax=ax1, palette='Set2')
        ax1.set_title("Keselamatan Berdasarkan Jenis Kelamin")
        ax1.legend(title='Status', labels=['Tidak Selamat', 'Selamat'])
        st.pyplot(fig1)

    with fig_col2:
        fig2, ax2 = plt.subplots()
        sns.countplot(data=df, x='Pclass', hue='Survived', ax=ax2, palette='viridis')
        ax2.set_title("Keselamatan Berdasarkan Kelas Tiket")
        ax2.legend(title='Status', labels=['Tidak Selamat', 'Selamat'])
        st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(10, 4))
    sns.histplot(data=df, x='Age', hue='Survived', kde=True, bins=30, ax=ax3)
    ax3.set_title("Distribusi Usia Penumpang terhadap Keselamatan")
    st.pyplot(fig3)

elif menu == "Evaluasi & Metric Model":
    st.title("📈 Evaluasi & Metric Model")
    st.write("Hasil pengujian model **Random Forest** pada 20% data testing (`train_test_split`).")

    df_clean = preprocess_data(df)
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    X = df_clean[features]
    y = df_clean['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.2%}")
    m2.metric("Precision", f"{prec:.2%}")
    m3.metric("Recall", f"{rec:.2%}")
    m4.metric("F1-Score", f"{f1:.2%}")

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                    xticklabels=['Tidak Selamat', 'Selamat'],
                    yticklabels=['Tidak Selamat', 'Selamat'])
        ax_cm.set_xlabel('Prediksi')
        ax_cm.set_ylabel('Aktual')
        st.pyplot(fig_cm)

    with c2:
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, target_names=['Tidak Selamat', 'Selamat'], output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

else:
    st.title("ℹ️ Tentang Proyek")
    st.write("""
    Aplikasi ini dibuat untuk memenuhi tugas **Ujian Akhir Semester (UAS)** mata kuliah **Machine Learning** (Universitas Pamulang).
    - **Dataset:** Titanic: Machine Learning from Disaster (Kaggle)
    - **Algoritma:** Random Forest Classifier (`scikit-learn`)
    - **Framework:** Streamlit
    """)
