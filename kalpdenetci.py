import ast
import numpy as np
import pandas as pd
 
def kod_denetle(kod_metni):
    """KATMAN 1 (AST): Python kodunu calistirmadan okur, islem sirasi hatasini yakalar."""
    uyarilar = []
    try:
        agac = ast.parse(kod_metni)  # Kodu satir satir incelemek icin agaca cevirir
    except SyntaxError as e:
        return {"durum": "HATA", "risk_puani": 0, "uyarilar": [f"Kod yazim hatasi (Satir {e.lineno})"]}
 
    bolme_satiri = None
    cagrilan_riskliler = []
    # Veriyi bolmeden once yapilirsa sizintiya yol acan fonksiyonlar:
    riskli_metotlar = {"fit_transform", "fit_resample"}
 
    for dugum in ast.walk(agac):
        if isinstance(dugum, ast.Call):
            isim = ""
            if isinstance(dugum.func, ast.Name):
                isim = dugum.func.id
            elif isinstance(dugum.func, ast.Attribute):
                isim = dugum.func.attr
            satir = getattr(dugum, "lineno", 0)
 
            if isim == "train_test_split":
                if bolme_satiri is None or satir < bolme_satiri:
                    bolme_satiri = satir
            elif isim in riskli_metotlar:
                cagrilan_riskliler.append((isim, satir))
 
    if bolme_satiri is None:
        uyarilar.append("UYARI: Kodda 'train_test_split' bulunamadi (veri bolunmemis olabilir).")
    else:
        for isim, satir in cagrilan_riskliler:
            if satir < bolme_satiri:
                uyarilar.append(
                    f"KRITIK ON ISLEME SIZINTISI (Satir {satir}): '{isim}()' islemi, "
                    f"train_test_split (Satir {bolme_satiri}) oncesinde cagrilmis!"
                )
 
    risk_puani = min(100, len(uyarilar) * 50)
    durum = "SIZINTI TESPIT EDILDI" if uyarilar else "TEMIZ"
    return {"durum": durum, "risk_puani": risk_puani, "uyarilar": uyarilar}
 
 
def kopya_satir_denetle(X_train, X_test):
    """KATMAN 2A: Egitim ve Test tablolarinda birebir ayni (kopya) satir var mi bakar."""
    egitim_kume = set(pd.util.hash_pandas_object(X_train.reset_index(drop=True), index=False))
    test_hash = pd.util.hash_pandas_object(X_test.reset_index(drop=True), index=False)
    kopya_sayisi = int(test_hash.isin(egitim_kume).sum())
    oran = (kopya_sayisi / len(X_test)) * 100 if len(X_test) > 0 else 0.0
    uyari = None
    if kopya_sayisi > 0:
        uyari = f"VERI CAKISMASI SIZINTISI: Test verisinin %{oran:.1f}'i ({kopya_sayisi} satir) egitimde tekrar ediyor!"
    return {"kopya_sayisi": kopya_sayisi, "oran": round(oran, 2), "uyari": uyari}
 
 
def shap_denetle(model, X_test_sayisal, ozellik_adlari, esik=45.0):
    """KATMAN 2B (SHAP): Tek bir sutun kararin %45+ kismini tek basina yonetiyorsa uyarir."""
    try:
        import shap
        aciklayici = shap.TreeExplainer(model)
        degerler = aciklayici.shap_values(X_test_sayisal[:100])
        if isinstance(degerler, list):
            etki = np.abs(degerler[1]).mean(axis=0)
        elif degerler.ndim == 3:
            etki = np.abs(degerler[:, :, 1]).mean(axis=0)
        else:
            etki = np.abs(degerler).mean(axis=0)
        yontem = "SHAP"
    except Exception:
        etki = model.feature_importances_
        yontem = "Ozellik Onemi"
 
    toplam = etki.sum() if etki.sum() > 0 else 1.0
    yuzdeler = (etki / toplam) * 100
    en_idx = int(np.argmax(yuzdeler))
    baskin_ad = ozellik_adlari[en_idx]
    baskin_oran = float(yuzdeler[en_idx])
 
    uyari = None
    if baskin_oran >= esik:
        uyari = (
            f"KESTIRME OGRENME / KOPYA SUTUN SUPHESI ({yontem}): "
            f"'{baskin_ad}' sutunu kararin %{baskin_oran:.1f}'ini tek basina belirliyor!"
        )
    return {
        "yontem": yontem, "en_baskin_sutun": baskin_ad,
        "en_baskin_oran": round(baskin_oran, 2),
        "tum_oranlar": dict(zip(ozellik_adlari, np.round(yuzdeler, 2))),
        "uyari": uyari
    }
