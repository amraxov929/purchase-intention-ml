"""Arayüzde koşturulacak en iyi modeli tüm veriyle eğitip kaydeder.

Model ve öznitelik kümesi, deney sonuçlarına (sonuclar/<senaryo>/ozet.json) göre seçilir:
    python egit_son_model.py --senaryo secili
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "backend"))
import cekirdek as ck  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--senaryo", choices=["tam", "secili"], required=True)
    args = ap.parse_args()
    import pandas as pd
    D = KOK / "deneyler" / "sonuclar"
    kf = pd.read_csv(D / args.senaryo / "kfold_metrikler_ortalama.csv", index_col=0)
    ho = pd.read_csv(D / args.senaryo / "dis_tutma_metrikler.csv", index_col=0)
    en_iyi_uzun = kf.sort_values(["F1-skoru", "AUC"], ascending=False).index[0]  # deney.py ile aynı ölçüt
    ad = [a for a, u in ck.MODEL_UZUN.items() if u == en_iyi_uzun][0]
    ozn = ck.TUM_OZNITELIKLER if args.senaryo == "tam" else \
        json.loads((D / "oznitelik_secimi.json").read_text("utf-8"))["secilen"]
    ozet = {"kfold_ortalama": kf.to_dict(orient="index"), "dis_tutma": ho.to_dict(orient="index")}

    df = ck.veri_oku(str(KOK / "data" / "online_shoppers_intention.csv"))
    y = df[ck.HEDEF].values
    model = ck.TamModel(ad, ozn).fit(df, y)

    alanlar = []
    for c in ozn:
        a = {"ad": c, "etiket": ck.OZNITELIK_TR[c]}
        if c in ck.KATEGORIK:
            a["tur"] = "secim"
            sayim = df[c].value_counts()
            a["secenekler"] = sorted(sayim.index.tolist(), key=lambda v: (len(v), v)) if c != "Month" else \
                [m for m in ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] if m in sayim]
            a["varsayilan"] = str(sayim.index[0])
        elif c in ck.IKILI:
            a.update(tur="ikili", varsayilan=0)
        else:
            s = df[c]
            a.update(tur="sayi", min=0.0, max=float(s.max()), varsayilan=float(round(s.median(), 4)),
                     adim=0.0001 if s.max() <= 1 else (1 if c in ("Administrative", "Informational", "ProductRelated") else 0.1))
        alanlar.append(a)

    # örnek oturumlar (arayüzdeki hızlı doldurma düğmeleri için)
    rng = np.random.RandomState(7)
    p = model.predict_proba(df)[:, 1]
    alici = df[(y == 1) & (p > 0.85)].sample(1, random_state=rng).iloc[0]
    gezgin = df[(y == 0) & (p < 0.05)].sample(1, random_state=rng).iloc[0]
    ornek = {"alici": {c: (alici[c].item() if hasattr(alici[c], "item") else alici[c]) for c in ozn},
             "gezgin": {c: (gezgin[c].item() if hasattr(gezgin[c], "item") else gezgin[c]) for c in ozn}}

    arka = df[ozn].sample(200, random_state=0)
    meta = {"model": ad, "model_uzun": ck.MODEL_UZUN[ad], "senaryo": args.senaryo, "oznitelikler": ozn,
            "alanlar": alanlar, "ornekler": ornek,
            "kfold": ozet["kfold_ortalama"][ck.MODEL_UZUN[ad]],
            "dis_tutma": ozet["dis_tutma"][ck.MODEL_UZUN[ad]],
            "pozitif_orani": float(y.mean()), "n": int(len(y))}
    (KOK / "backend" / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "arka_plan": arka}, KOK / "backend" / "models" / "en_iyi_model.joblib")
    (KOK / "backend" / "models" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), "utf-8")
    print("Kaydedildi:", ad, ozn)


if __name__ == "__main__":
    main()
