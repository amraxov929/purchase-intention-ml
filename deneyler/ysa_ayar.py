"""YSA hiperparametre ayarı (yalnızca dışarıda tutma EĞİTİM kümesi içinde %85/%15 iç doğrulama).

İlk denemede (64-32 nöron, alpha=1e-3, lr=1e-3) doğrulama kaybı ~10. epoch'tan sonra artarak
aşırı öğrenme göstermiştir. Bu betik 150 epoch sabitken daha güçlü düzenlileştirme seçeneklerini karşılaştırır.
Test kümesi hiçbir aşamada kullanılmaz.
"""
import sys
import warnings
from itertools import product
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "backend"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

import cekirdek as ck


def dene(gizli, alpha, lr, df, y, tr, va):
    on = ck.on_isleyici(ck.TUM_OZNITELIKLER)
    Xtr = on.fit_transform(df.iloc[tr][ck.TUM_OZNITELIKLER])
    Xva = on.transform(df.iloc[va][ck.TUM_OZNITELIKLER])
    Xb, yb = ck.asiri_ornekle(Xtr, y[tr])
    m = ck.EpochMLP(hidden_layer_sizes=gizli, alpha=alpha, learning_rate_init=lr, batch_size=256, epochs=150)
    m.fit(Xb, yb, Xva, y[va])
    p = m.predict_proba(Xva)[:, 1]
    h = m.history_
    return {"gizli": str(gizli), "alpha": alpha, "lr": lr,
            "val_kayip_min": min(h["dogrulama_kayip"]), "val_kayip_son": h["dogrulama_kayip"][-1],
            "kayip_artisi": h["dogrulama_kayip"][-1] - min(h["dogrulama_kayip"]),
            "F1": f1_score(y[va], p >= .5), "AUC": roc_auc_score(y[va], p)}


df = ck.veri_oku(str(KOK / "data" / "online_shoppers_intention.csv"))
y = df[ck.HEDEF].values
tr_i, _ = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=ck.TOHUM)
tr, va = train_test_split(tr_i, test_size=0.15, stratify=y[tr_i], random_state=ck.TOHUM)
izgara = list(product([(64, 32), (32, 16), (16,)], [1e-3, 1e-2, 1e-1, 1.0], [1e-4, 3e-4]))
r = Parallel(n_jobs=12)(delayed(dene)(g, a, l, df, y, tr, va) for g, a, l in izgara)
t = pd.DataFrame(r).sort_values("val_kayip_son")
t.round(4).to_csv(KOK / "deneyler" / "sonuclar" / "ysa_ayar.csv", index=False, encoding="utf-8-sig")
print(t.round(4).to_string(index=False))
