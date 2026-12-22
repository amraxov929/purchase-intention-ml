"""Satın Alma Niyeti Karar Destek Sistemi – Flask arka ucu.

Çalıştırma:
    cd backend
    python app.py            # http://127.0.0.1:5000

Uç noktalar:
    GET  /               Arayüz (frontend/templates/index.html)
    GET  /api/meta       Form alanları, model bilgisi, örnek oturumlar
    POST /api/tahmin     predict + predict_proba + SHAP katkıları
    POST /api/rapor      Tahminin yapay zekâ ile yorumlanması (NVIDIA NIM, yoksa kural tabanlı)
    POST /api/pdf        Rapor metnini PDF olarak üretir
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, render_template, request, send_file

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "backend"))
import cekirdek as ck  # noqa: E402

app = Flask(__name__, template_folder=str(KOK / "frontend" / "templates"),
            static_folder=str(KOK / "frontend" / "static"))

PAKET = joblib.load(KOK / "backend" / "models" / "en_iyi_model.joblib")
MODEL: ck.TamModel = PAKET["model"]
META = json.loads((KOK / "backend" / "models" / "meta.json").read_text("utf-8"))
SINIF = {0: "Satın almayacak", 1: "Satın alacak"}
# Ağaç topluluklarında (RF, DT) TreeSHAP katkıları olasılık, LightGBM'de log-odds ölçeğindedir
SHAP_OLCEK = "log-odds" if MODEL.ad == "LightGBM" else "olasılık"

LLM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen/qwen4-35b-a3b")

# ---------------------------------------------------------------- SHAP açıklayıcı
import shap  # noqa: E402

if MODEL.ad in ("RF", "LightGBM", "DT"):
    _ACIKLAYICI = shap.TreeExplainer(MODEL.model_)
else:
    _arka = MODEL.donustur(PAKET["arka_plan"])[:50]
    _ACIKLAYICI = shap.Explainer(lambda X: MODEL.model_.predict_proba(X)[:, 1], _arka, algorithm="permutation")


def girdi_tablosu(veri: dict) -> pd.DataFrame:
    satir = {}
    for a in META["alanlar"]:
        v = veri.get(a["ad"], a["varsayilan"])
        if a["tur"] == "sayi":
            v = float(v)
            if v < 0:
                raise ValueError(f"{a['etiket']} negatif olamaz.")
        elif a["tur"] == "ikili":
            v = int(v in (1, "1", True, "true", "on"))
        else:
            v = str(v)
        satir[a["ad"]] = v
    return pd.DataFrame([satir])


def shap_katkilari(df: pd.DataFrame) -> list[dict]:
    X = MODEL.donustur(df)
    if MODEL.ad in ("RF", "LightGBM", "DT"):
        sv = _ACIKLAYICI.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        sv = sv[0]
    else:
        sv = _ACIKLAYICI(X).values[0]
    kol = MODEL.kolon_adlari()
    toplam: dict[str, float] = {}
    for k, v in zip(kol, sv):
        o = ck.kolon_ozgun(k)
        toplam[o] = toplam.get(o, 0.0) + float(v)
    sirali = sorted(toplam.items(), key=lambda t: abs(t[1]), reverse=True)
    def _d(x):
        x = x.item() if hasattr(x, "item") else x
        return round(x, 4) if isinstance(x, float) else x
    return [{"oznitelik": o, "etiket": ck.OZNITELIK_TR[o], "deger": _d(df.iloc[0][o]),
             "katki": round(v, 4), "yon": "artırıyor" if v > 0 else "azaltıyor"} for o, v in sirali]


def tahmin_yap(veri: dict) -> dict:
    df = girdi_tablosu(veri)
    olas = MODEL.predict_proba(df)[0]          # predict_proba
    sinif = int(MODEL.predict(df)[0])          # predict
    guven = float(olas[sinif])
    return {
        "predict": sinif,
        "predict_proba": [round(float(olas[0]), 4), round(float(olas[1]), 4)],
        "sinif_adi": SINIF[sinif],
        "guven": round(guven, 4),
        "mesaj": f"%{guven * 100:.0f} olasılıkla {SINIF[sinif]}.",
        "katkilar": shap_katkilari(df),
        "shap_olcek": SHAP_OLCEK,
        "girdi": {k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[0].to_dict().items()},
    }


# ---------------------------------------------------------------- AI rapor
def _istem(t: dict) -> str:
    girdiler = "\n".join(f"- {ck.OZNITELIK_TR[k]} ({k}): {v}" for k, v in t["girdi"].items())
    katki = "\n".join(f"- {k['etiket']}: değer={k['deger']}, SHAP katkısı={k['katki']:+.3f} "
                      f"(satın alma olasılığını {k['yon']})" for k in t["katkilar"][:8])
    m = META["kfold"]
    return f"""Sen bir e-ticaret veri analistisin. Aşağıda bir web sitesi oturumu için makine öğrenmesi modelinin
satın alma tahmini ve SHAP açıklaması var. Bu tahmini yorumlayan, Türkçe, resmi ve anlaşılır bir rapor yaz.

MODEL: {META['model_uzun']} (10-kat çapraz doğrulamada doğruluk={m['Doğruluk']:.3f}, duyarlılık={m['Duyarlılık']:.3f},
özgüllük={m['Özgüllük']:.3f}, F1={m['F1-skoru']:.3f}, AUC={m['AUC']:.3f}). Veri: UCI Online Shoppers Purchasing Intention.

OTURUM GİRDİLERİ:
{girdiler}

TAHMİN: predict() = {t['predict']} ({t['sinif_adi']}), predict_proba() = [satın almama: {t['predict_proba'][0]:.3f},
satın alma: {t['predict_proba'][1]:.3f}]. Sonuç: {t['mesaj']}

EN ETKİLİ ÖZNİTELİKLER (SHAP, {SHAP_OLCEK} ölçeğinde; pozitif değer satın alma olasılığını artırır):
{katki}

Raporu şu başlıklarla, düz metin olarak (Markdown, yıldız, diyez kullanmadan) yaz:
1. Tahmin Özeti
2. Tahmini Belirleyen Etkenler
3. Güvenilirlik ve Sınırlılıklar
4. Öneriler (site yönetimi/pazarlama için 2-4 somut eylem)
Toplam 220-320 kelime olsun. Sayıları uydurma, yalnızca verilenleri kullan."""


def _kural_tabanli_rapor(t: dict) -> str:
    k = t["katkilar"]
    art = [x for x in k if x["katki"] > 0][:3]
    aza = [x for x in k if x["katki"] < 0][:3]
    m = META["kfold"]
    s = [
        "1. Tahmin Özeti",
        f"Model ({META['model_uzun']}) bu oturum için {t['mesaj']} predict() çıktısı {t['predict']}, "
        f"predict_proba() çıktısı [{t['predict_proba'][0]:.3f}, {t['predict_proba'][1]:.3f}] şeklindedir.",
        "",
        "2. Tahmini Belirleyen Etkenler",
    ]
    if art:
        s.append("Satın alma olasılığını artıran etkenler: " +
                 "; ".join(f"{x['etiket']} = {x['deger']} (SHAP {x['katki']:+.3f})" for x in art) + ".")
    if aza:
        s.append("Satın alma olasılığını azaltan etkenler: " +
                 "; ".join(f"{x['etiket']} = {x['deger']} (SHAP {x['katki']:+.3f})" for x in aza) + ".")
    s += ["", "3. Güvenilirlik ve Sınırlılıklar",
          f"Model 10-kat çapraz doğrulamada %{m['Doğruluk'] * 100:.1f} doğruluk, %{m['Duyarlılık'] * 100:.1f} "
          f"duyarlılık ve %{m['Özgüllük'] * 100:.1f} özgüllük elde etmiştir. Tahmin olasılıksaldır; veri seti tek bir "
          "e-ticaret sitesinin bir yıllık oturumlarından oluştuğundan başka sitelere genellenmesi sınırlıdır.",
          "", "4. Öneriler"]
    if t["predict"] == 0:
        s.append("Oturum satın almaya dönüşmeyecek görünmektedir. Çıkış niyeti algılandığında indirim/kargo kampanyası "
                 "gösterilmesi, ürün sayfalarında karşılaştırma ve stok bilgisinin öne çıkarılması önerilir.")
    else:
        s.append("Oturum yüksek satın alma eğilimindedir. Ödeme adımlarının sadeleştirilmesi ve sepet hatırlatmaları "
                 "ile dönüşümün güvenceye alınması önerilir; agresif indirim gereksiz olabilir.")
    return "\n".join(s)


def ai_rapor(t: dict) -> tuple[str, str]:
    anahtar = os.environ.get("NVIDIA_API_KEY")
    if anahtar:
        try:
            r = requests.post(LLM_URL, headers={"Authorization": f"Bearer {anahtar}"}, timeout=60, json={
                "model": LLM_MODEL, "temperature": 0.3, "max_tokens": 1500,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": _istem(t)}]})
            r.raise_for_status()
            metin = r.json()["choices"][0]["message"].get("content") or ""
            metin = re.sub(r"<think>.*?</think>", "", metin, flags=re.S)
            metin = re.sub(r"[*#`]+", "", metin)
            metin = "\n".join(sat.strip() for sat in metin.splitlines()).strip()
            if len(metin) > 80:
                return metin, f"LLM ({LLM_MODEL})"
        except Exception as e:  # ağ yoksa kural tabanlı rapora düş
            app.logger.warning("LLM hatası: %s", e)
    return _kural_tabanli_rapor(t), "Kural tabanlı şablon (LLM erişilemedi)"


# ---------------------------------------------------------------- PDF
def _font_yollari():
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return d / "DejaVuSans.ttf", d / "DejaVuSans-Bold.ttf"


def _shap_png(katkilar: list[dict]) -> bytes:
    k = katkilar[:8][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh([x["etiket"] for x in k], [x["katki"] for x in k],
            color=["#2e7d32" if x["katki"] > 0 else "#c62828" for x in k])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP katkısı (+: satın almayı artırır, −: azaltır)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=160)
    plt.close(fig)
    return b.getvalue()


def _goster(v):
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".").replace(".", ",") if v % 1 else f"{int(v)}"
    return str(v)


def pdf_uret(t: dict, rapor: str) -> bytes:
    from fpdf import FPDF
    normal, kalin = _font_yollari()
    pdf = FPDF(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.add_font("DV", "", str(normal))
    pdf.add_font("DV", "B", str(kalin))
    pdf.add_page()
    pdf.set_font("DV", "B", 15)
    pdf.cell(0, 9, "Satın Alma Niyeti – Yapay Zekâ Tahmin Raporu", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("DV", "", 9)
    pdf.cell(0, 6, f"Oluşturulma: {datetime.now():%d.%m.%Y %H:%M}   •   Model: {META['model_uzun']}",
             new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(3)
    renk = (46, 125, 50) if t["predict"] == 1 else (198, 40, 40)
    pdf.set_fill_color(*renk)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("DV", "B", 14)
    pdf.cell(0, 12, t["mesaj"], new_x="LMARGIN", new_y="NEXT", align="C", fill=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_fill_color(255, 255, 255)
    pdf.set_font("DV", "", 9.5)
    pdf.cell(0, 7, f"predict() = {t['predict']}    predict_proba() = [{t['predict_proba'][0]:.4f}, {t['predict_proba'][1]:.4f}]",
             new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(2)
    pdf.set_font("DV", "B", 11)
    pdf.cell(0, 7, "Oturum girdileri", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DV", "", 9.5)
    with pdf.table(col_widths=(60, 40), text_align=("LEFT", "RIGHT"), line_height=6) as tablo:
        tablo.row(["Öznitelik", "Değer"])
        for k, v in t["girdi"].items():
            tablo.row([ck.OZNITELIK_TR[k], _goster(v)])
    pdf.ln(3)
    pdf.set_font("DV", "B", 11)
    pdf.cell(0, 7, "Tahmine etki eden öznitelikler (SHAP)", new_x="LMARGIN", new_y="NEXT")
    pdf.image(io.BytesIO(_shap_png(t["katkilar"])), w=165)
    pdf.ln(2)
    pdf.set_font("DV", "B", 11)
    pdf.cell(0, 7, "Yapay zekâ yorumu", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DV", "", 10)
    pdf.multi_cell(0, 5.4, rapor)
    pdf.ln(2)
    pdf.set_font("DV", "", 8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(0, 4.2, "Bu rapor bir makine öğrenmesi modelinin olasılıksal çıktısına dayanır ve karar desteği "
                           "amaçlıdır. Kastamonu Üniversitesi Bilgisayar Mühendisliği – Makine Öğrenmesinin Temelleri "
                           "dersi ödev projesi (Ali Amrahov).")
    return bytes(pdf.output())


# ---------------------------------------------------------------- rotalar
@app.get("/")
def anasayfa():
    return render_template("index.html")


@app.get("/api/meta")
def meta():
    return jsonify(META)


@app.post("/api/tahmin")
def api_tahmin():
    try:
        return jsonify(tahmin_yap(request.get_json(force=True)))
    except (ValueError, TypeError) as e:
        return jsonify({"hata": str(e)}), 400


@app.post("/api/rapor")
def api_rapor():
    t = tahmin_yap(request.get_json(force=True))
    metin, kaynak = ai_rapor(t)
    return jsonify({"rapor": metin, "kaynak": kaynak, "tahmin": t})


@app.post("/api/pdf")
def api_pdf():
    govde = request.get_json(force=True)
    t = tahmin_yap(govde.get("girdi", {}))
    rapor = govde.get("rapor") or _kural_tabanli_rapor(t)
    return send_file(io.BytesIO(pdf_uret(t, rapor)), mimetype="application/pdf", as_attachment=True,
                     download_name=f"AI_Tahmin_Raporu_{datetime.now():%Y%m%d_%H%M}.pdf")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
