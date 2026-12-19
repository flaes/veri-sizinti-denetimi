import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from denetci import kod_denetle, kopya_satir_denetle, shap_denetle

st.set_page_config(page_title="Veri Sizintisi Denetim Araci", layout="wide")
st.title("Makine Ogrenmesi Veri Sizintisi Denetim Yazilimi")
st.caption("Kod Sirasi (AST) + Veri Cakismasi + SHAP Tabanli Otomatik Denetci")


def csv_guvenli_oku(dosya):
    """CSV dosyasini virgul/noktali virgul ve kodlama farklarina karsi okur."""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        for sep in (",", ";"):
            try:
                dosya.seek(0)
                okunan = pd.read_csv(dosya, encoding=enc, sep=sep)
                if okunan.shape[1] > 1:
                    return okunan
            except Exception:
                continue
    dosya.seek(0)
    return pd.read_csv(dosya)


s1, s2, s3 = st.tabs([
    "1. Kod Denetimi (AST)",
    "2. Veri & SHAP Denetimi",
    "3. Proje Ozeti",
])

# --- SEKME 1: PYTHON KODU DENETIMI (AST) ---
with s1:
    st.subheader("Python Kodunuzu Yukleyin veya Ornek Kodla Canli Test Edin")
    c1, c2 = st.columns(2)
    ornek_sizintili = (
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "X = StandardScaler().fit_transform(X)\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)"
    )
    ornek_temiz = (
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\n"
        "boru = Pipeline([('olcek', StandardScaler())])"
    )
    if c1.button("Ornek SIZINTILI Kod Yukle"):
        st.session_state["kod"] = ornek_sizintili
    if c2.button("Ornek TEMIZ Kod Yukle"):
        st.session_state["kod"] = ornek_temiz
    kod = st.text_area(
        "Denetlenecek Python Kodu:",
        value=st.session_state.get("kod", ornek_sizintili),
        height=160,
    )
    if st.button("Kodu Tara (AST Analizi)", type="primary"):
        sonuc = kod_denetle(kod)
        if sonuc["durum"] == "TEMIZ":
            st.success("KOD SIRASI TEMIZ: Veri bolme oncesi sizinti tespit edilmedi.")
        else:
            st.error(f"SIZINTI TESPIT EDILDI! (Risk Puani: {sonuc['risk_puani']}/100)")
            for u in sonuc["uyarilar"]:
                st.warning(u)
        st.info("Cozum: Olcekleme/eksik veri islemlerini train_test_split SONRASI Pipeline yapin.")

# --- SEKME 2: VERI VE SHAP DENETIMI ---
with s2:
    st.subheader("Veri Seti & SHAP Kestirme Ogrenme Canli Testi")
    secim = st.radio(
        "Veri Kaynagi:",
        ["Hazir Ornek Veri Ile Dene (Juri Hizli Demo)", "Kendi CSV Dosyami Yukle"],
    )
    if secim.startswith("Hazir"):
        # DUZELTME: n_redundant=1 eklendi (4 + 1 = 5 <= n_features=5)
        X_a, y_a = make_classification(
            n_samples=350,
            n_features=5,
            n_informative=4,
            n_redundant=1,
            random_state=42,
        )
        df = pd.DataFrame(
            X_a, columns=["Yas", "Tansiyon", "Kolesterol", "Nabiz", "Seker"]
        )
        df["Hedef"] = y_a
        hedef = "Hedef"
    else:
        yuklenen = st.file_uploader("Anonim CSV dosyasi secin", type=["csv"])
        df = csv_guvenli_oku(yuklenen) if yuklenen else None
        hedef = (
            st.selectbox("Hedef Sutunu Secin:", df.columns)
            if df is not None
            else None
        )

    kopya_satir_ekle = st.checkbox("Test icin kopya satir sizintisi enjekte et (%25)")
    kopya_sutun_ekle = st.checkbox("Test icin kopya sutun (kestirme ogrenme) enjekte et")
    esik = st.slider("SHAP Baskinlik Uyari Esigi (%)", 30, 80, 45)

    if df is not None and st.button("Veri ve SHAP Denetimini Baslat", type="primary"):
        temiz_df = df.dropna(subset=[hedef]).copy()
        X = temiz_df.drop(columns=[hedef]).select_dtypes(include=[np.number]).copy()
        X = X.dropna(axis=1, how="all")
        if X.shape[1] == 0:
            st.error("Hedef sutun disinda sayisal ozellik sutunu bulunamadi.")
            st.stop()

        y_ham = temiz_df[hedef]
        try:
            y = y_ham.astype(int)
        except Exception:
            y = pd.Series(pd.factorize(y_ham)[0], index=y_ham.index)

        if y.nunique() < 2:
            st.error("Hedef sutunda en az 2 farkli sinif (orn. 0 ve 1) olmali.")
            st.stop()

        if kopya_sutun_ekle:
            rng = np.random.default_rng(42)
            if y.nunique() == 2:
                s = sorted(y.unique())
                ters_y = np.where(y == s[0], s[1], s[0])
                X["kopya_ilac_sutunu"] = np.where(rng.random(len(y)) < 0.95, y, ters_y)
            else:
                X["kopya_ilac_sutunu"] = y.values

        strat = y if y.value_counts().min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=strat
        )
        # Egitim kumesinde tamamen bos kalan sutunlari cikar
        gecerli_sutunlar = X_tr.dropna(axis=1, how="all").columns
        X_tr = X_tr[gecerli_sutunlar]
        X_te = X_te[gecerli_sutunlar]

        if kopya_satir_ekle:
            k = max(1, int(len(X_te) * 0.25))
            X_tr = pd.concat([X_tr, X_te.iloc[:k]], ignore_index=True)
            y_tr = pd.concat([y_tr, y_te.iloc[:k]], ignore_index=True)

        imp = SimpleImputer(strategy="median")
        X_tr_d = pd.DataFrame(imp.fit_transform(X_tr), columns=gecerli_sutunlar)
        X_te_d = pd.DataFrame(imp.transform(X_te), columns=gecerli_sutunlar)

        rf = RandomForestClassifier(n_estimators=80, random_state=42).fit(X_tr_d, y_tr)
        if y.nunique() == 2:
            f1 = f1_score(
                y_te,
                rf.predict(X_te_d),
                average="binary",
                pos_label=max(y.unique()),
            )
        else:
            f1 = f1_score(y_te, rf.predict(X_te_d), average="macro")

        r_satir = kopya_satir_denetle(X_tr_d, X_te_d)
        r_shap = shap_denetle(rf, X_te_d, list(gecerli_sutunlar), esik=esik)

        m1, m2, m3 = st.columns(3)
        m1.metric("Model F1-Score", f"{f1:.3f}")
        m2.metric("Egitim-Test Kopya Satir", f"%{r_satir['oran']}")
        m3.metric(f"En Baskin Sutun ({r_shap['yontem']})", f"%{r_shap['en_baskin_oran']}")

        if not r_satir["uyari"] and not r_shap["uyari"]:
            st.success("VERI VE MODEL TEMIZ: Kopya satir veya tekil sutun baskinligi yok.")
        else:
            if r_satir["uyari"]:
                st.error(r_satir["uyari"])
            if r_shap["uyari"]:
                st.error(r_shap["uyari"])

        fig, ax = plt.subplots(figsize=(6, 3.2))
        sira = pd.Series(r_shap["tum_oranlar"]).sort_values()
        renkler = ["#C62828" if v >= esik else "#2E7D32" for v in sira.values]
        sira.plot(kind="barh", color=renkler, ax=ax)
        ax.axvline(esik, color="black", linestyle="--", label=f"Esik (%{esik})")
        ax.set_xlabel("Model Kararina Etki (%)")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --- SEKME 3: PROJE OZETI ---
with s3:
    st.markdown("### Projenin Amaci")
    st.write(
        "Bu yazilim, makine ogrenmesi calismalarinda veri sizintisini yayin oncesinde "
        "AST kod analizi, kopya satir kontrolu ve SHAP denetimiyle yakalamak icindir."
    )
