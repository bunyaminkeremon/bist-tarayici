#!/usr/bin/env python3
"""
BIST + Kripto Tarayici — Arayuz (buton)
=======================================
Terminalde tek sefer baslatirsin, sonra tarayicidaki sayfada TARA'ya basarsin.

KURULUM (tek sefer):
    pip3 install streamlit
BASLATMA:
    cd ~/Desktop/bist-tarayici
    python3 -m streamlit run app.py
-> Tarayicida acilir (http://localhost:8501).
"""
import pandas as pd
import streamlit as st

import bist_b_screener as s

st.set_page_config(page_title="Tarayici", page_icon="📊", layout="wide")

with st.sidebar:
    st.header("Ayarlar")
    varlik = st.radio("Varlık", ["BIST (hisse)", "Kripto (Binance)"], index=0)
    is_kripto = varlik.startswith("Kripto")

    mode_label = st.radio(
        "Mod", ["B — Dip dönüş", "A — Trend takibi"], index=0,
        help="B: düşmüş, tekrar yükselebilir. A: güçlü trendde, devam edebilir.")
    mode_code = "A" if mode_label.startswith("A") else "B"

    para = "USDT" if is_kripto else "TL"
    sermaye = st.number_input(f"Sermaye ({para})", min_value=0, value=100000, step=1000)
    risk = st.number_input("İşlem başı risk %", min_value=0.1, value=1.0, step=0.5)
    min_score = st.slider("Minimum skor", 0, 5, 3, help="3 = seçici, 2 = daha geniş liste")
    hedef = st.number_input("Min kâr tabanı %", min_value=1.0, value=5.0, step=1.0,
                            help="Satış değil; +%X'e gelince trailing stop başlat")
    stop_atr = st.number_input("Stop ATR çarpanı", min_value=0.5, value=2.0, step=0.5)
    if is_kripto:
        coin_n = st.slider("Kaç coin taransın (en likit)", 30, 300, 120, step=10)
    workers = st.slider("Paralel indirme", 1, 10, 5 if is_kripto else 3)
    st.divider()
    if is_kripto:
        st.caption("Veri: Binance (gerçek zamanlı, anahtar gerekmez). Endeks = BTC.")
    else:
        st.caption("Veri: yfinance (~15 dk gecikmeli, son kapanmış 4h bar).")

ad = "Kripto" if is_kripto else "BIST"
if mode_code == "A":
    st.title(f"📈 {ad} A-Modu — Trend Takibi")
    st.caption("Güçlü yükseliş trendinde, devam edebilecek varlıklar. "
               "Yatırım tavsiyesi değildir; emir anında borsadan canlı fiyat teyit et.")
else:
    st.title(f"📉 {ad} B-Modu — Dip Dönüş")
    st.caption("Düşmüş, tekrar yükselebilecek varlıklar. "
               "Yatırım tavsiyesi değildir; emir anında borsadan canlı fiyat teyit et.")

scan_key = f"{varlik} | {mode_label}"

if st.button("🔍 TARA", type="primary", width="stretch"):
    prog = st.progress(0.0)
    status = st.empty()

    def cb(done, total):
        prog.progress(min(done / total, 1.0))
        status.text(f"{done}/{total} tarandı...")

    try:
        if is_kripto:
            import kripto_tarayici as k
            cfg = s.Config(interval="4h", min_score=int(min_score), mode=mode_code,
                           sermaye=float(sermaye), risk_pct=float(risk), hedef_pct=float(hedef),
                           stop_atr=float(stop_atr), workers=int(workers),
                           min_turnover_tl=500_000.0)
            df = k.tara_kripto(cfg, top_n=int(coin_n), progress=cb)
        else:
            cfg = s.Config(interval="4h", min_score=int(min_score), mode=mode_code,
                           alinabilir=True, temel=True,
                           sermaye=float(sermaye), risk_pct=float(risk), hedef_pct=float(hedef),
                           stop_atr=float(stop_atr), workers=int(workers), use_cache=False)
            df = s.tara_alinabilir(cfg, "tickers.txt", "exclusions.txt", progress=cb)
        st.session_state["sonuc"] = df
        st.session_state["zaman"] = pd.Timestamp.now().strftime("%H:%M:%S")
        st.session_state["scan_key"] = scan_key
    except Exception as e:
        st.error(f"Tarama hatası: {e}")
        st.session_state["sonuc"] = pd.DataFrame()
    finally:
        prog.empty()
        status.empty()

if "sonuc" in st.session_state:
    if st.session_state.get("scan_key") and st.session_state["scan_key"] != scan_key:
        st.warning(f"⚠️ '{scan_key}' seçili ama tablo '{st.session_state['scan_key']}' "
                   "taramasından. Yeni sonuç için 🔍 **TARA**'ya bas.")
    df = st.session_state["sonuc"]
    if df is None or df.empty:
        st.warning("Ölçütü geçen alınabilir varlık YOK. Temiz setup yoksa işlem yapmamak da "
                   "bir karardır. Daha geniş bakmak için soldan 'Minimum skor'u 2 yap.")
    else:
        st.success(f"{len(df)} alınabilir  —  {st.session_state.get('scan_key','')}  —  "
                   f"tarama {st.session_state.get('zaman','')}")
        st.dataframe(df, width="stretch", hide_index=True)
        st.info(
            f"**stop** = zarar-kes.  **min_kar** = +%{hedef:g} TABAN (satış değil; oraya gelince "
            f"stopu yukarı çek ve fiyat tepe yaptıkça sürükle — trailing).  "
            f"**lot/miktar/tutar** = sabit %{risk:g} riske göre öneri."
        )
        st.caption("Karar senin: grafiğe bak, haber kontrol et, emir anında canlı fiyata göre stop/miktarı güncelle.")
else:
    st.info("Soldan ayarları seç, sonra **TARA** butonuna bas.")
