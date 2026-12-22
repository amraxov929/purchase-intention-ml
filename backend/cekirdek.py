"""Ortak çekirdek: veri okuma, ön işleme, model tanımları ve YSA (epoch kayıtlı MLP).

Hem deney betikleri (deneyler/) hem de web arayüzü (backend/app.py) bu modülü kullanır;
kaydedilen model dosyalarının (joblib) açılabilmesi için sınıflar burada tanımlıdır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier

TOHUM = 42
HEDEF = "Revenue"

# Özgün 17 öznitelik ve grupları
SAYISAL_CARPIK = [  # sağa çarpık sayım/süre değişkenleri -> log1p
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "PageValues",
]
SAYISAL_ORAN = ["BounceRates", "ExitRates", "SpecialDay"]
KATEGORIK = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]
IKILI = ["Weekend"]
TUM_OZNITELIKLER = SAYISAL_CARPIK + SAYISAL_ORAN + KATEGORIK + IKILI

OZNITELIK_TR = {
    "Administrative": "Yönetimsel sayfa sayısı",
    "Administrative_Duration": "Yönetimsel sayfa süresi (sn)",
    "Informational": "Bilgilendirici sayfa sayısı",
    "Informational_Duration": "Bilgilendirici sayfa süresi (sn)",
    "ProductRelated": "Ürün sayfası sayısı",
    "ProductRelated_Duration": "Ürün sayfası süresi (sn)",
    "BounceRates": "Hemen çıkma oranı",
    "ExitRates": "Çıkış oranı",
    "PageValues": "Sayfa değeri",
    "SpecialDay": "Özel güne yakınlık",
    "Month": "Ay",
    "OperatingSystems": "İşletim sistemi kodu",
    "Browser": "Tarayıcı kodu",
    "Region": "Bölge kodu",
    "TrafficType": "Trafik kaynağı kodu",
    "VisitorType": "Ziyaretçi tipi",
    "Weekend": "Hafta sonu",
}

# Ablasyon için anlamlı öznitelik grupları
OZNITELIK_GRUPLARI = {
    "Sayfa değeri (PageValues)": ["PageValues"],
    "Sayfa sayıları ve süreleri": ["Administrative", "Administrative_Duration", "Informational",
                                    "Informational_Duration", "ProductRelated", "ProductRelated_Duration"],
    "Hemen çıkma / çıkış oranları": ["BounceRates", "ExitRates"],
    "Zaman bilgisi (ay, özel gün, hafta sonu)": ["Month", "SpecialDay", "Weekend"],
    "Teknik bilgiler (OS, tarayıcı, bölge, trafik)": ["OperatingSystems", "Browser", "Region", "TrafficType"],
    "Ziyaretçi tipi": ["VisitorType"],
}

MODEL_ADLARI = ["LR", "KNN", "SVM", "DT", "YSA", "RF", "LightGBM"]
MODEL_UZUN = {
    "LR": "Lojistik Regresyon",
    "KNN": "k-En Yakın Komşu",
    "SVM": "Destek Vektör Makinesi",
    "DT": "Karar Ağacı",
    "YSA": "Yapay Sinir Ağı (MLP)",
    "RF": "Rastgele Orman (Bagging)",
    "LightGBM": "LightGBM (Boosting)",
}


def veri_oku(yol: str) -> pd.DataFrame:
    df = pd.read_csv(yol)
    df = df.drop_duplicates().reset_index(drop=True)
    df["Weekend"] = df["Weekend"].astype(int)
    df[HEDEF] = df[HEDEF].astype(int)
    for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        df[c] = df[c].astype(str)
    return df


def on_isleyici(oznitelikler: list[str], log_donusum: bool = True, olcekleme: bool = True) -> ColumnTransformer:
    """Seçilen özniteliklere göre ön işleme hattı kurar."""
    carpik = [c for c in SAYISAL_CARPIK if c in oznitelikler]
    oran = [c for c in SAYISAL_ORAN + IKILI if c in oznitelikler]
    kat = [c for c in KATEGORIK if c in oznitelikler]
    adimlar = []
    if carpik:
        a = []
        if log_donusum:
            a.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        a.append(("olc", StandardScaler() if olcekleme else "passthrough"))
        adimlar.append(("carpik", Pipeline(a), carpik))
    if oran:
        adimlar.append(("oran", StandardScaler() if olcekleme else "passthrough", oran))
    if kat:
        adimlar.append(("kat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                             sparse_output=False), kat))
    return ColumnTransformer(adimlar, verbose_feature_names_out=True)


class EpochMLP(BaseEstimator, ClassifierMixin):
    """Her epoch sonunda eğitim/doğrulama kaybı ve doğruluğunu kaydeden YSA.

    sklearn MLPClassifier.partial_fit ile her çağrıda verinin tamamı üzerinden
    bir tur (epoch) mini-batch Adam güncellemesi yapılır.
    """

    def __init__(self, hidden_layer_sizes=(64, 32), epochs=150, learning_rate_init=1e-3,
                 alpha=1e-3, batch_size=128, random_state=TOHUM):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.epochs = epochs
        self.learning_rate_init = learning_rate_init
        self.alpha = alpha
        self.batch_size = batch_size
        self.random_state = random_state

    @staticmethod
    def _kayip(p, y):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.net_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, activation="relu",
                                  solver="adam", alpha=self.alpha, batch_size=self.batch_size,
                                  learning_rate_init=self.learning_rate_init,
                                  random_state=self.random_state, shuffle=True)
        rng = np.random.RandomState(self.random_state)
        self.history_ = {"egitim_kayip": [], "egitim_dogruluk": [], "dogrulama_kayip": [], "dogrulama_dogruluk": []}
        for _ in range(self.epochs):
            idx = rng.permutation(len(y))
            self.net_.partial_fit(X[idx], y[idx], classes=self.classes_)
            p = self.net_.predict_proba(X)[:, 1]
            self.history_["egitim_kayip"].append(self._kayip(p, y))
            self.history_["egitim_dogruluk"].append(float(np.mean((p >= 0.5) == y)))
            if X_val is not None:
                pv = self.net_.predict_proba(np.asarray(X_val, dtype=float))[:, 1]
                self.history_["dogrulama_kayip"].append(self._kayip(pv, np.asarray(y_val)))
                self.history_["dogrulama_dogruluk"].append(float(np.mean((pv >= 0.5) == np.asarray(y_val))))
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def model_olustur(ad: str):
    if ad == "LR":
        return LogisticRegression(max_iter=3000, C=1.0, random_state=TOHUM)
    if ad == "KNN":
        return KNeighborsClassifier(n_neighbors=15, weights="distance")
    if ad == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=TOHUM)
    if ad == "DT":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=TOHUM)
    if ad == "YSA":
        # ysa_ayar.py ile yalnızca eğitim kümesi içinde seçildi (güçlü L2 düzenlileştirme)
        return EpochMLP(hidden_layer_sizes=(32, 16), alpha=1.0, learning_rate_init=3e-4, batch_size=256, epochs=150)
    if ad == "RF":
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=1, random_state=TOHUM)
    if ad == "LightGBM":
        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=TOHUM, verbose=-1, n_jobs=1)
    raise ValueError(ad)


def asiri_ornekle(X: np.ndarray, y: np.ndarray, tohum: int = TOHUM):
    """Azınlık sınıfını (satın alma) rastgele yineleyerek sınıfları dengeler. Yalnızca eğitim verisine uygulanır."""
    rng = np.random.RandomState(tohum)
    poz = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    az, cok = (poz, neg) if len(poz) < len(neg) else (neg, poz)
    ek = rng.choice(az, size=len(cok) - len(az), replace=True)
    idx = rng.permutation(np.concatenate([np.arange(len(y)), ek]))
    return X[idx], y[idx]


class TamModel:
    """Ön işleyici + (isteğe bağlı aşırı örnekleme ile eğitilmiş) sınıflandırıcı."""

    def __init__(self, ad: str, oznitelikler: list[str], log_donusum=True, olcekleme=True, dengeleme=True):
        self.ad = ad
        self.oznitelikler = list(oznitelikler)
        self.log_donusum = log_donusum
        self.olcekleme = olcekleme
        self.dengeleme = dengeleme

    def fit(self, df: pd.DataFrame, y, df_val=None, y_val=None):
        self.on_ = on_isleyici(self.oznitelikler, self.log_donusum, self.olcekleme)
        X = self.on_.fit_transform(df[self.oznitelikler])
        y = np.asarray(y)
        if self.dengeleme:
            X, y = asiri_ornekle(X, y)
        self.model_ = model_olustur(self.ad)
        if self.ad == "YSA" and df_val is not None:
            self.model_.fit(X, y, self.on_.transform(df_val[self.oznitelikler]), np.asarray(y_val))
        else:
            self.model_.fit(X, y)
        return self

    def donustur(self, df):
        return self.on_.transform(df[self.oznitelikler])

    def predict_proba(self, df):
        return self.model_.predict_proba(self.donustur(df))

    def predict(self, df):
        return (self.predict_proba(df)[:, 1] >= 0.5).astype(int)

    def kolon_adlari(self):
        return list(self.on_.get_feature_names_out())


def kolon_ozgun(kolon: str) -> str:
    """Dönüştürülmüş kolon adını (örn. kat__Month_Nov) özgün öznitelik adına çevirir."""
    govde = kolon.split("__", 1)[1]
    for c in sorted(TUM_OZNITELIKLER, key=len, reverse=True):
        if govde == c or govde.startswith(c + "_"):
            return c
    return govde
