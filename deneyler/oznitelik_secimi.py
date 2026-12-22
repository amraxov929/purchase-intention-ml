"""Öznitelik seçimi: Karşılıklı bilgi (mutual information) sıralaması + iç çapraz doğrulama ile k seçimi.

Sızıntıyı önlemek için seçim yalnızca dışarıda tutma deneyindeki EĞİTİM kümesi (%80) üzerinde yapılır.
1) Her özgün öznitelik için hedefle karşılıklı bilgi (MI) hesaplanır (5 tohum ortalaması).
2) MI sırasına göre ilk k öznitelik (k = 3..17) ile LightGBM modeli eğitim kümesinde 5-kat
   iç çapraz doğrulama ile değerlendirilir.
3) En yüksek ortalama F1'e bir standart hata mesafesindeki en küçük k seçilir (tutumluluk ilkesi).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "backend"))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import cekirdek as ck

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
CIKTI = KOK / "deneyler" / "sonuclar"
SEK = CIKTI / "oznitelik_secimi_sekiller"
SEK.mkdir(parents=True, exist_ok=True)


def degerlendir(oz, df, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=ck.TOHUM)
    f = []
    for tr, te in skf.split(df, y):
        m = ck.TamModel("LightGBM", oz).fit(df.iloc[tr], y[tr])
        f.append(f1_score(y[te], m.predict(df.iloc[te])))
    return np.mean(f), np.std(f) / np.sqrt(len(f))


def main():
    df = ck.veri_oku(str(KOK / "data" / "online_shoppers_intention.csv"))
    y = df[ck.HEDEF].values
    tr_i, _ = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=ck.TOHUM)
    dtr, ytr = df.iloc[tr_i].reset_index(drop=True), y[tr_i]

    X = dtr[ck.TUM_OZNITELIKLER].copy()
    ayrik = []
    for c in X.columns:
        if c in ck.KATEGORIK:
            X[c] = X[c].astype("category").cat.codes
        ayrik.append(c in ck.KATEGORIK or c in ck.IKILI)
    mi = np.mean([mutual_info_classif(X.values, ytr, discrete_features=np.array(ayrik), random_state=s)
                  for s in range(5)], axis=0)
    mi = pd.Series(mi, index=ck.TUM_OZNITELIKLER).sort_values(ascending=False)
    print(mi.round(4))

    ks = list(range(3, len(mi) + 1))
    sonuc = Parallel(n_jobs=8)(delayed(degerlendir)(list(mi.index[:k]), dtr, ytr) for k in ks)
    tab = pd.DataFrame({"k": ks, "F1": [s[0] for s in sonuc], "SH": [s[1] for s in sonuc],
                        "Eklenen öznitelik": [mi.index[k - 1] for k in ks]})
    en = tab["F1"].idxmax()
    esik = tab.loc[en, "F1"] - tab.loc[en, "SH"]
    k_sec = int(tab[tab["F1"] >= esik]["k"].min())
    secilen = list(mi.index[:k_sec])
    print(tab.round(4))
    print("Seçilen k =", k_sec, secilen)

    mi.rename("MI").to_csv(CIKTI / "oznitelik_mi.csv", encoding="utf-8-sig")
    tab.round(4).to_csv(CIKTI / "oznitelik_k_secimi.csv", index=False, encoding="utf-8-sig")
    (CIKTI / "oznitelik_secimi.json").write_text(json.dumps(
        {"yontem": "Karşılıklı bilgi sıralaması + 5-kat iç CV (LightGBM, F1) + 1-SH kuralı",
         "mi": mi.round(5).to_dict(), "k": k_sec, "secilen": secilen,
         "elenen": [c for c in ck.TUM_OZNITELIKLER if c not in secilen]}, ensure_ascii=False, indent=2), "utf-8")

    fig, eks = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = eks[0]
    renk = ["dimgray" if c in secilen else "lightgray" for c in mi.index]
    ax.barh([ck.OZNITELIK_TR[c] for c in mi.index][::-1], mi.values[::-1], color=renk[::-1])
    ax.set_xlabel("Karşılıklı bilgi (nat)")
    ax.set_title("(a) Özniteliklerin hedefle karşılıklı bilgisi")
    ax.grid(axis="x", alpha=0.3)
    ax = eks[1]
    ax.errorbar(tab["k"], tab["F1"], yerr=tab["SH"], fmt="o-", color="black", capsize=3)
    ax.axhline(esik, ls="--", color="grey", lw=0.8, label="En iyi − 1 SH")
    ax.axvline(k_sec, ls=":", color="tab:red", label=f"Seçilen k = {k_sec}")
    ax.set_xlabel("Kullanılan öznitelik sayısı (k)")
    ax.set_ylabel("5-kat iç CV F1-skoru")
    ax.set_title("(b) Öznitelik sayısına göre başarım")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SEK / "oznitelik_secimi.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
