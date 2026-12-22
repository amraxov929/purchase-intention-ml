"""Deneysel çalışmalar: 5 sınıflandırıcı + 2 topluluk öğrenmesi yöntemi.

Kullanım:
    python deney.py --senaryo tam      # 17 öznitelikli tam veri
    python deney.py --senaryo secili   # oznitelik_secimi.py sonrası seçilmiş öznitelikler

Üretilenler (sonuclar/<senaryo>/):
    - Dışarıda tutma (%80/%20) ve 10-kat çapraz doğrulama metrik tabloları (CSV)
    - YSA eğitim/doğrulama kayıp ve doğruluk grafikleri (150 epoch)
    - Karışıklık matrisleri, ROC eğrileri
    - McNemar testi p-değeri matrisleri
    - Ablasyon çalışması ve SHAP analizi (en iyi model)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
os.environ["PYTHONPATH"] = str(KOK / "backend") + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(KOK / "backend"))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binom, chi2
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

import cekirdek as ck

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 11,
                     "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})

K_KAT = 10
N_JOBS = 10


# ----------------------------------------------------------------------------- metrikler
def metrikler(y, p_olasilik):
    y_hat = (p_olasilik >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
    return {
        "Doğruluk": accuracy_score(y, y_hat),
        "Duyarlılık": tp / (tp + fn) if tp + fn else 0.0,
        "Özgüllük": tn / (tn + fp) if tn + fp else 0.0,
        "Kesinlik": precision_score(y, y_hat, zero_division=0),
        "F1-skoru": f1_score(y, y_hat, zero_division=0),
        "AUC": roc_auc_score(y, p_olasilik),
    }


def mcnemar(y, a, b):
    """a, b: iki modelin sınıf tahminleri. (istatistik, p, b01, b10) döndürür."""
    da, db = a == y, b == y
    n01 = int(np.sum(da & ~db))   # A doğru, B yanlış
    n10 = int(np.sum(~da & db))   # A yanlış, B doğru
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0, n01, n10
    if n < 25:  # kesin binom testi
        p = min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5))
        return float("nan"), float(p), n01, n10
    ist = (abs(n01 - n10) - 1) ** 2 / n  # süreklilik düzeltmeli
    return float(ist), float(chi2.sf(ist, 1)), n01, n10


# ----------------------------------------------------------------------------- eğitim birimleri
def egit_tahmin(ad, ozn, df_tr, y_tr, df_te, y_te, ysa_val=None, **ayar):
    t0 = time.time()
    m = ck.TamModel(ad, ozn, **ayar)
    if ad == "YSA":
        if ysa_val == "ic":  # dışarıda tutma: eğitim kümesinin %15'i doğrulama
            tr_i, va_i = train_test_split(np.arange(len(y_tr)), test_size=0.15, stratify=y_tr,
                                          random_state=ck.TOHUM)
            m.fit(df_tr.iloc[tr_i], y_tr[tr_i], df_tr.iloc[va_i], y_tr[va_i])
        else:  # k-kat: katın test parçası sabit epoch sayısıyla yalnızca izleme amaçlı
            m.fit(df_tr, y_tr, df_te, y_te)
        gecmis = m.model_.history_
    else:
        m.fit(df_tr, y_tr)
        gecmis = None
    p = m.predict_proba(df_te)[:, 1]
    return p, gecmis, time.time() - t0, m


def kat_isi(ad, ozn, df, y, tr, te, k, **ayar):
    p, gecmis, sure, _ = egit_tahmin(ad, ozn, df.iloc[tr], y[tr], df.iloc[te], y[te], **ayar)
    return ad, k, te, p, gecmis, sure


def cv_calistir(modeller, ozn, df, y, **ayar):
    skf = StratifiedKFold(n_splits=K_KAT, shuffle=True, random_state=ck.TOHUM)
    katlar = list(skf.split(df, y))
    isler = [delayed(kat_isi)(ad, ozn, df, y, tr, te, k, **ayar)
             for ad in modeller for k, (tr, te) in enumerate(katlar)]
    sonuc = Parallel(n_jobs=N_JOBS, verbose=0)(isler)
    cikti = {}
    for ad in modeller:
        oof = np.zeros(len(y))
        kat_m, gecmisler, sureler = [], [], []
        for (a, k, te, p, g, s) in sonuc:
            if a != ad:
                continue
            oof[te] = p
            kat_m.append(metrikler(y[te], p))
            sureler.append(s)
            if g:
                gecmisler.append(g)
        cikti[ad] = {"oof": oof, "katlar": kat_m, "gecmis": gecmisler, "sure": float(np.mean(sureler))}
    return cikti


# ----------------------------------------------------------------------------- grafikler
def cm_grafik(y, olasiliklar: dict, baslik, yol):
    n = len(olasiliklar)
    fig, eks = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, (ad, p) in zip(eks.ravel(), olasiliklar.items()):
        cm = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.3)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() * 0.7 else "black")
        ax.set_xticks([0, 1], ["Almadı", "Aldı"])
        ax.set_yticks([0, 1], ["Almadı", "Aldı"])
        ax.set_xlabel("Tahmin edilen")
        ax.set_ylabel("Gerçek")
        ax.set_title(ck.MODEL_UZUN[ad])
    for ax in eks.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(baslik)
    fig.tight_layout()
    fig.savefig(yol)
    plt.close(fig)


def roc_grafik(y, olasiliklar: dict, baslik, yol):
    stiller = ["-", "--", "-.", ":", "-", "--", "-."]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for (ad, p), ls in zip(olasiliklar.items(), stiller):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, ls, lw=1.6, label=f"{ck.MODEL_UZUN[ad]} (AUC = {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Yanlış pozitif oranı (1 − özgüllük)")
    ax.set_ylabel("Doğru pozitif oranı (duyarlılık)")
    ax.set_title(baslik)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.savefig(yol)
    plt.close(fig)


def ysa_grafik(gecmisler: list[dict], baslik, yol):
    ep = np.arange(1, len(gecmisler[0]["egitim_kayip"]) + 1)
    fig, eks = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, anahtar, ad in [(eks[0], "kayip", "Kayıp (ikili çapraz entropi)"), (eks[1], "dogruluk", "Doğruluk")]:
        for tur, etiket, ls in [("egitim", "Eğitim", "-"), ("dogrulama", "Doğrulama", "--")]:
            M = np.array([g[f"{tur}_{anahtar}"] for g in gecmisler])
            ort = M.mean(0)
            ax.plot(ep, ort, ls, color="black" if tur == "egitim" else "tab:red", lw=1.5, label=etiket)
            if len(gecmisler) > 1:
                ax.fill_between(ep, M.min(0), M.max(0), alpha=0.15,
                                color="black" if tur == "egitim" else "tab:red")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ad)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(baslik)
    fig.tight_layout()
    fig.savefig(yol)
    plt.close(fig)


def mcnemar_grafik(P: pd.DataFrame, baslik, yol):
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    L = -np.log10(P.values.astype(float).clip(1e-300))
    np.fill_diagonal(L, np.nan)
    im = ax.imshow(L, cmap="Greys", vmin=0, vmax=10)
    for i in range(len(P)):
        for j in range(len(P)):
            if i == j:
                continue
            p = P.values[i, j]
            ax.text(j, i, "<1e-4" if p < 1e-4 else f"{p:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if L[i, j] > 6 else "black")
    ax.set_xticks(range(len(P)), P.columns, rotation=45)
    ax.set_yticks(range(len(P)), P.index)
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label("−log10(p)")
    ax.set_title(baslik)
    fig.savefig(yol)
    plt.close(fig)


# ----------------------------------------------------------------------------- ana akış
def tablo(sozluk_listesi, indeks):
    return pd.DataFrame(sozluk_listesi, index=indeks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--senaryo", choices=["tam", "secili"], default="tam")
    args = ap.parse_args()
    sen = args.senaryo
    CIKTI = KOK / "deneyler" / "sonuclar" / sen
    SEK = CIKTI / "sekiller"
    SEK.mkdir(parents=True, exist_ok=True)
    etiket = "Tüm öznitelikler" if sen == "tam" else "Seçilmiş öznitelikler"

    df = ck.veri_oku(str(KOK / "data" / "online_shoppers_intention.csv"))
    y = df[ck.HEDEF].values
    if sen == "tam":
        ozn = ck.TUM_OZNITELIKLER
    else:
        ozn = json.loads((KOK / "deneyler" / "sonuclar" / "oznitelik_secimi.json").read_text("utf-8"))["secilen"]
    print(f"[{sen}] {len(df)} örnek, {len(ozn)} öznitelik: {ozn}")

    # ------------------------------------------------ 1a) Dışarıda tutma
    tr_i, te_i = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=ck.TOHUM)
    df_tr, df_te, y_tr, y_te = df.iloc[tr_i], df.iloc[te_i], y[tr_i], y[te_i]
    t0 = time.time()
    hs = Parallel(n_jobs=7)(delayed(egit_tahmin)(ad, ozn, df_tr, y_tr, df_te, y_te, ysa_val="ic")
                            for ad in ck.MODEL_ADLARI)
    ho = {ad: r for ad, r in zip(ck.MODEL_ADLARI, hs)}
    ho_p = {ad: r[0] for ad, r in ho.items()}
    ho_tab = tablo([metrikler(y_te, ho_p[a]) for a in ck.MODEL_ADLARI], [ck.MODEL_UZUN[a] for a in ck.MODEL_ADLARI])
    ho_tab["Eğitim süresi (sn)"] = [ho[a][2] for a in ck.MODEL_ADLARI]
    ho_tab.round(4).to_csv(CIKTI / "dis_tutma_metrikler.csv", encoding="utf-8-sig")
    print(f"Dışarıda tutma bitti ({time.time() - t0:.0f} sn)\n", ho_tab.round(4))
    cm_grafik(y_te, ho_p, f"Karışıklık matrisleri – dışarıda tutma ({etiket})", SEK / "cm_dis_tutma.png")
    roc_grafik(y_te, ho_p, f"ROC eğrileri – dışarıda tutma ({etiket})", SEK / "roc_dis_tutma.png")
    ysa_grafik([ho["YSA"][1]], f"YSA eğitim ve doğrulama eğrileri – dışarıda tutma ({etiket})",
               SEK / "ysa_dis_tutma.png")

    # ------------------------------------------------ 1b) 10-kat çapraz doğrulama
    t0 = time.time()
    cv = cv_calistir(ck.MODEL_ADLARI, ozn, df, y)
    satirlar = []
    for a in ck.MODEL_ADLARI:
        K = pd.DataFrame(cv[a]["katlar"])
        satirlar.append({f"{c}": f"{K[c].mean():.4f} ± {K[c].std():.4f}" for c in K.columns})
    cv_tab = pd.DataFrame(satirlar, index=[ck.MODEL_UZUN[a] for a in ck.MODEL_ADLARI])
    cv_tab.to_csv(CIKTI / "kfold_metrikler.csv", encoding="utf-8-sig")
    cv_ort = pd.DataFrame({ck.MODEL_UZUN[a]: pd.DataFrame(cv[a]["katlar"]).mean() for a in ck.MODEL_ADLARI}).T
    cv_ort.round(4).to_csv(CIKTI / "kfold_metrikler_ortalama.csv", encoding="utf-8-sig")
    print(f"10-kat CV bitti ({time.time() - t0:.0f} sn)\n", cv_tab)
    oof = {a: cv[a]["oof"] for a in ck.MODEL_ADLARI}
    cm_grafik(y, oof, f"Karışıklık matrisleri – 10-kat çapraz doğrulama, katlar dışı tahminler ({etiket})",
              SEK / "cm_kfold.png")
    roc_grafik(y, oof, f"ROC eğrileri – 10-kat çapraz doğrulama ({etiket})", SEK / "roc_kfold.png")
    ysa_grafik(cv["YSA"]["gecmis"], f"YSA eğitim ve doğrulama eğrileri – 10 katın ortalaması ({etiket})",
               SEK / "ysa_kfold.png")

    # ------------------------------------------------ 2) McNemar
    mc_kayit = {}
    for ad_p, yy, tahmin in [("dis_tutma", y_te, ho_p), ("kfold", y, oof)]:
        isim = [ck.MODEL_ADLARI[i] for i in range(len(ck.MODEL_ADLARI))]
        P = pd.DataFrame(np.ones((7, 7)), index=isim, columns=isim)
        satir = []
        for a, b in combinations(isim, 2):
            ist, p, n01, n10 = mcnemar(yy, (tahmin[a] >= .5).astype(int), (tahmin[b] >= .5).astype(int))
            P.loc[a, b] = P.loc[b, a] = p
            satir.append({"Model A": a, "Model B": b, "A doğru-B yanlış": n01, "A yanlış-B doğru": n10,
                          "Ki-kare": round(ist, 3) if ist == ist else "kesin", "p": p,
                          "Anlamlı (α=0,05)": "Evet" if p < 0.05 else "Hayır",
                          "Anlamlı (Bonferroni α=0,05/21)": "Evet" if p < 0.05 / 21 else "Hayır"})
        pd.DataFrame(satir).to_csv(CIKTI / f"mcnemar_{ad_p}.csv", index=False, encoding="utf-8-sig")
        P.to_csv(CIKTI / f"mcnemar_p_{ad_p}.csv", encoding="utf-8-sig")
        mc_kayit[ad_p] = satir
        mcnemar_grafik(P, f"McNemar p-değerleri – {'dışarıda tutma' if ad_p == 'dis_tutma' else '10-kat CV'}"
                          f" ({etiket})", SEK / f"mcnemar_{ad_p}.png")

    # ------------------------------------------------ en iyi model (10-kat ortalama F1, eşitlikte AUC)
    sira = cv_ort.sort_values(["F1-skoru", "AUC"], ascending=False)
    en_iyi_uzun = sira.index[0]
    en_iyi = [a for a in ck.MODEL_ADLARI if ck.MODEL_UZUN[a] == en_iyi_uzun][0]
    print("En iyi model:", en_iyi)

    # ------------------------------------------------ 3) Ablasyon (en iyi model, 10-kat CV)
    t0 = time.time()
    varyantlar = [("Tam model (referans)", ozn, {})]
    varyantlar.append(("Sınıf dengeleme (aşırı örnekleme) yok", ozn, {"dengeleme": False}))
    if en_iyi in ("LR", "KNN", "SVM", "YSA"):
        varyantlar.append(("Log dönüşümü yok", ozn, {"log_donusum": False}))
        varyantlar.append(("Standartlaştırma yok", ozn, {"olcekleme": False}))
    for g, cols in ck.OZNITELIK_GRUPLARI.items():
        kalan = [c for c in ozn if c not in cols]
        if len(kalan) < len(ozn) and kalan:
            varyantlar.append((f"− {g}", kalan, {}))
    abl = []
    for ad_v, oz_v, ayar in varyantlar:
        r = cv_calistir([en_iyi], oz_v, df, y, **ayar)[en_iyi]
        K = pd.DataFrame(r["katlar"])
        abl.append({"Varyant": ad_v, "Öznitelik sayısı": len(oz_v),
                    **{c: K[c].mean() for c in ["Doğruluk", "Duyarlılık", "Özgüllük", "F1-skoru", "AUC"]},
                    "F1 std": K["F1-skoru"].std()})
    abl = pd.DataFrame(abl)
    ref = abl.iloc[0]
    abl["ΔF1"] = abl["F1-skoru"] - ref["F1-skoru"]
    abl["ΔAUC"] = abl["AUC"] - ref["AUC"]
    abl.round(4).to_csv(CIKTI / "ablasyon.csv", index=False, encoding="utf-8-sig")
    print(f"Ablasyon bitti ({time.time() - t0:.0f} sn)\n", abl.round(4))
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(abl) + 1.2))
    a2 = abl.iloc[1:].iloc[::-1]
    ax.barh(a2["Varyant"], a2["ΔF1"], color=["tab:red" if v < 0 else "tab:green" for v in a2["ΔF1"]])
    ax.axvline(0, color="black", lw=0.8)
    for i, v in enumerate(a2["ΔF1"]):
        ax.text(v, i, f" {v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_xlabel(f"F1-skorundaki değişim (referans F1 = {ref['F1-skoru']:.3f})")
    ax.set_title(f"Ablasyon çalışması – {ck.MODEL_UZUN[en_iyi]} ({etiket})")
    ax.grid(axis="x", alpha=0.3)
    xl = np.abs(a2["ΔF1"]).max() * 1.35
    ax.set_xlim(-xl, max(xl * 0.35, a2["ΔF1"].max() * 1.4))
    fig.savefig(SEK / "ablasyon.png")
    plt.close(fig)

    # ------------------------------------------------ 4) SHAP (en iyi model, dışarıda tutma test kümesi)
    import shap
    m = ho[en_iyi][3]
    X_te = m.donustur(df_te)
    kol = m.kolon_adlari()
    if en_iyi in ("RF", "LightGBM", "DT"):
        exp = shap.TreeExplainer(m.model_)
        sv = exp.shap_values(X_te)
        if isinstance(sv, list):
            sv = sv[1]
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        X_goster = X_te
    else:
        rng = np.random.RandomState(0)
        arka = m.donustur(df_tr).take(rng.choice(len(df_tr), 100, replace=False), axis=0)
        sec = rng.choice(len(X_te), 400, replace=False)
        X_goster = X_te[sec]
        exp = shap.Explainer(lambda X: m.model_.predict_proba(X)[:, 1], arka, algorithm="permutation")
        sv = exp(X_goster).values
    kol_tr = [k.split("__", 1)[1] for k in kol]
    plt.figure()
    shap.summary_plot(sv, X_goster, feature_names=kol_tr, max_display=15, show=False)
    plt.title(f"SHAP özet grafiği – {ck.MODEL_UZUN[en_iyi]} ({etiket})", fontsize=11)
    plt.savefig(SEK / "shap_ozet.png")
    plt.close("all")
    # özgün özniteliğe göre toplanmış ortalama |SHAP|
    ozgun = [ck.kolon_ozgun(k) for k in kol]
    S = pd.DataFrame(np.abs(sv), columns=kol).T.groupby(ozgun).sum().T.mean().sort_values()
    S.to_csv(CIKTI / "shap_onem.csv", header=["Ortalama |SHAP|"], encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(S) + 1))
    ax.barh([ck.OZNITELIK_TR[c] for c in S.index], S.values, color="dimgray")
    ax.set_xlabel("Ortalama |SHAP değeri| (model çıktısına ortalama etki)")
    ax.set_title(f"Öznitelik önemleri (SHAP) – {ck.MODEL_UZUN[en_iyi]} ({etiket})")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(SEK / "shap_bar.png")
    plt.close(fig)
    # tek örnek için şelale grafiği: test kümesindeki ilk satın alma yapan oturum
    try:
        i_poz = int(np.where(y_te[: len(X_goster)] == 1)[0][0]) if X_goster is X_te else 0
        ev = exp.expected_value
        ev = ev[1] if np.ndim(ev) else ev
        e = shap.Explanation(values=sv[i_poz], base_values=float(ev), data=X_goster[i_poz], feature_names=kol_tr)
        plt.figure()
        shap.plots.waterfall(e, max_display=12, show=False)
        plt.title("Tek bir oturum için SHAP şelale grafiği", fontsize=11)
        plt.savefig(SEK / "shap_selale.png")
        plt.close("all")
    except Exception as ex:  # açıklayıcı tipi şelale desteklemezse atla
        print("Şelale grafiği atlandı:", ex)

    # ------------------------------------------------ kayıt
    ozet = {
        "senaryo": sen, "oznitelikler": ozn, "n": int(len(df)), "pozitif_orani": float(y.mean()),
        "en_iyi_model": en_iyi,
        "dis_tutma": ho_tab.round(4).to_dict(orient="index"),
        "kfold_ortalama": cv_ort.round(4).to_dict(orient="index"),
        "kfold_sure": {a: cv[a]["sure"] for a in ck.MODEL_ADLARI},
        "mcnemar": mc_kayit,
        "ablasyon": abl.round(4).to_dict(orient="records"),
        "shap_onem": S.sort_values(ascending=False).round(4).to_dict(),
    }
    (CIKTI / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2, default=float), "utf-8")
    np.savez_compressed(CIKTI / "tahminler.npz", y_te=y_te, y=y,
                        **{f"ho_{a}": ho_p[a] for a in ck.MODEL_ADLARI}, **{f"oof_{a}": oof[a] for a in ck.MODEL_ADLARI})
    print("Tamam:", CIKTI)


if __name__ == "__main__":
    main()
