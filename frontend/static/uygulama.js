// Satın Alma Niyeti Karar Destek Sistemi – ön yüz
const AY = { Feb: "Şubat", Mar: "Mart", May: "Mayıs", June: "Haziran", Jul: "Temmuz", Aug: "Ağustos",
             Sep: "Eylül", Oct: "Ekim", Nov: "Kasım", Dec: "Aralık" };
const ZIYARETCI = { Returning_Visitor: "Geri dönen ziyaretçi", New_Visitor: "Yeni ziyaretçi", Other: "Diğer" };
const ACIKLAMA = {
  PageValues: "Oturumda gezilen sayfaların, satın almaya giden yoldaki ortalama değeri (Google Analytics)",
  ExitRates: "Sayfaların oturumun son sayfası olma oranı (0–0,2)",
  BounceRates: "Siteye o sayfadan girip başka sayfaya geçmeden çıkma oranı (0–0,2)",
  ProductRelated: "Oturumda görüntülenen ürün sayfası sayısı",
  ProductRelated_Duration: "Ürün sayfalarında geçirilen toplam süre (saniye)",
  Administrative: "Hesap/yönetim sayfası ziyaret sayısı",
  Administrative_Duration: "Yönetim sayfalarında geçirilen süre (saniye)",
  Informational: "Bilgi sayfası (iletişim, SSS…) ziyaret sayısı",
  Informational_Duration: "Bilgi sayfalarında geçirilen süre (saniye)",
  TrafficType: "Ziyaretçinin geldiği trafik kaynağının kodu (1–20)",
  Month: "Oturumun gerçekleştiği ay",
  SpecialDay: "Oturumun özel bir güne (ör. Sevgililer Günü) yakınlığı (0–1)",
  VisitorType: "Ziyaretçinin siteye daha önce gelip gelmediği",
  Weekend: "Oturum hafta sonu mu?",
  OperatingSystems: "İşletim sistemi kodu", Browser: "Tarayıcı kodu", Region: "Bölge kodu",
};
let META = null, SON_GIRDI = null;
const $ = (s) => document.querySelector(s);
const tr = (x, n) => x.toFixed(n).replace(".", ",");

function secenekEtiketi(alan, v) {
  if (alan === "Month") return AY[v] || v;
  if (alan === "VisitorType") return ZIYARETCI[v] || v;
  if (alan === "TrafficType") return `Kaynak ${v}`;
  return v;
}

function formuKur() {
  const f = $("#form");
  f.innerHTML = "";
  for (const a of META.alanlar) {
    const d = document.createElement("div");
    let html = `<label for="f_${a.ad}">${a.etiket}<small>${ACIKLAMA[a.ad] || ""}</small></label>`;
    if (a.tur === "secim") {
      html += `<select id="f_${a.ad}" name="${a.ad}">` +
        a.secenekler.map((s) => `<option value="${s}" ${s == a.varsayilan ? "selected" : ""}>${secenekEtiketi(a.ad, s)}</option>`).join("") +
        `</select>`;
    } else if (a.tur === "ikili") {
      html += `<select id="f_${a.ad}" name="${a.ad}"><option value="0">Hayır</option><option value="1">Evet</option></select>`;
    } else {
      html += `<input id="f_${a.ad}" name="${a.ad}" type="number" min="0" max="${a.max}" step="${a.adim}" value="${a.varsayilan}" required>`;
    }
    d.innerHTML = html;
    f.appendChild(d);
  }
}

function girdiOku() {
  const g = {};
  for (const a of META.alanlar) {
    const el = $(`#f_${a.ad}`);
    if (a.tur === "sayi") {
      if (el.value === "" || isNaN(Number(el.value))) throw new Error(`"${a.etiket}" için geçerli bir sayı girin.`);
      g[a.ad] = Number(el.value);
    } else g[a.ad] = el.value;
  }
  return g;
}

function ornekDoldur(tur) {
  const o = META.ornekler[tur];
  for (const [k, v] of Object.entries(o)) { const el = $(`#f_${k}`); if (el) el.value = v; }
  return tahminEt();
}

async function post(url, govde) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(govde) });
  if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.hata || `Sunucu hatası (${r.status})`); }
  return r;
}

function sonucGoster(t) {
  $("#bos").hidden = true; $("#sonuc").hidden = false;
  const m = $("#mesaj");
  m.textContent = t.mesaj;
  m.className = "mesaj " + (t.predict === 1 ? "pozitif" : "negatif");
  $("#cubukDolu").style.width = (t.predict_proba[1] * 100).toFixed(1) + "%";
  $("#predict").textContent = `${t.predict}  →  ${t.sinif_adi}`;
  $("#proba").textContent = `[${t.predict_proba[0].toFixed(4)}, ${t.predict_proba[1].toFixed(4)}]  (almama, alma)`;
  const enb = Math.max(...t.katkilar.map((k) => Math.abs(k.katki)), 1e-6);
  $("#katkilar").innerHTML = t.katkilar.slice(0, 8).map((k) => {
    const gen = (Math.abs(k.katki) / enb) * 50;
    const stil = k.katki >= 0 ? `left:50%;width:${gen}%;background:#2e7d32` : `left:${50 - gen}%;width:${gen}%;background:#c62828`;
    return `<div class="katki"><span title="${k.oznitelik}">${k.etiket}</span>
      <div class="eks"><div class="orta"></div><div class="bar" style="${stil}"></div></div>
      <span class="sayi">${k.katki > 0 ? "+" : ""}${k.katki.toFixed(3)}</span></div>`;
  }).join("");
  $("#olcekNot").textContent = `Yeşil çubuklar satın alma olasılığını artırır, kırmızı çubuklar azaltır (${t.shap_olcek} ölçeğinde).`;
}

async function tahminEt() {
  $("#hata").textContent = "";
  try {
    SON_GIRDI = girdiOku();
    const t = await (await post("/api/tahmin", SON_GIRDI)).json();
    sonucGoster(t);
    $("#raporBtn").disabled = false;
    $("#pdfBtn").disabled = false;
    $("#rapor").value = "";
    $("#raporKaynak").textContent = "";
  } catch (e) { $("#hata").textContent = e.message; }
}

async function raporUret() {
  const b = $("#raporBtn");
  b.disabled = true; b.classList.add("yukleniyor"); b.textContent = "Rapor hazırlanıyor";
  try {
    const j = await (await post("/api/rapor", SON_GIRDI)).json();
    $("#rapor").value = j.rapor;
    $("#raporKaynak").textContent = "Kaynak: " + j.kaynak;
  } catch (e) { $("#hata").textContent = e.message; }
  b.disabled = false; b.classList.remove("yukleniyor"); b.textContent = "AI raporu oluştur";
}

async function pdfIndir() {
  try {
    const r = await post("/api/pdf", { girdi: SON_GIRDI, rapor: $("#rapor").value });
    const blob = await r.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = (r.headers.get("Content-Disposition") || "").split("filename=")[1]?.replace(/"/g, "") || "AI_Tahmin_Raporu.pdf";
    a.click();
  } catch (e) { $("#hata").textContent = e.message; }
}

(async function basla() {
  META = await (await fetch("/api/meta")).json();
  const m = META.kfold;
  $("#modelBilgi").innerHTML = [
    `Model: ${META.model_uzun}`, `10-kat doğruluk: %${tr(m["Doğruluk"] * 100, 1)}`,
    `F1: ${tr(m["F1-skoru"], 3)}`, `AUC: ${tr(m["AUC"], 3)}`, `${META.oznitelikler.length} öznitelik`,
  ].map((s) => `<span class="rozet">${s}</span>`).join("");
  formuKur();
  document.querySelectorAll("[data-ornek]").forEach((b) => b.addEventListener("click", () => ornekDoldur(b.dataset.ornek)));
  $("#tahminBtn").addEventListener("click", tahminEt);
  $("#raporBtn").addEventListener("click", raporUret);
  $("#pdfBtn").addEventListener("click", pdfIndir);
  // Tanıtım/ekran görüntüsü için: ?ornek=alici|gezgin&rapor=1
  const q = new URLSearchParams(location.search);
  if (q.get("ornek") && META.ornekler[q.get("ornek")]) {
    await ornekDoldur(q.get("ornek"));
    if (q.get("rapor") === "1") await raporUret();
  }
})();
