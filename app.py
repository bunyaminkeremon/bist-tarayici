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

NOT: Bu bir FIKIR TARAMASIDIR, kanitlanmis al sinyali degildir. Genis backtest bu
stratejinin saglam/kalici bir edge tasimadigini gosterdi; cikan hisseleri otomatik
'al' olarak gorme. Tarayici TEMIZ BIR EVREN suzer (likit + uzun vade yukari + piyasa
rejimi + makul oynaklik); stop/seviye/pozisyonu grafik + haber + kendi yorumunla SEN
belirlersin. (BIST'te otomatik stop/lot cikarilmistir.)
"""
import os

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

    # BIST evreni: likit 300 (varsayilan) ya da tüm BIST
    evren = "Likit 300"
    if not is_kripto:
        evren = st.radio(
            "Evren", ["Likit 300", "Tüm BIST"], index=0,
            help="Likit 300: en çok işlem gören 300 hisse (gerçekten tradeable, daha temiz). "
                 "Tüm BIST: ~600 hisse (küçük/likit olmayanlar dahil).")

    min_score = st.slider("Minimum skor", 0, 5, 3, help="3 = seçici, 2 = daha geniş liste")

    # Risk/pozisyon ayarlari YALNIZCA KRIPTO icin.
    # BIST'te otomatik stop/lot/hedef cikarildi: stop ve seviyeyi grafikte SEN belirlersin.
    if is_kripto:
        sermaye = st.number_input("Sermaye (USDT)", min_value=0, value=100000, step=1000)
        risk = st.number_input("İşlem başı risk %", min_value=0.1, value=1.0, step=0.5)
        hedef = st.number_input("Min kâr tabanı %", min_value=1.0, value=5.0, step=1.0,
                                help="Satış değil; +%X'e gelince trailing stop başlat")
        stop_atr = st.number_input("Stop ATR çarpanı", min_value=0.5, value=2.0, step=0.5)
        coin_n = st.slider("Kaç coin taransın (en likit)", 30, 300, 120, step=10)

    workers = st.slider("Paralel indirme", 1, 10, 5 if is_kripto else 3)
    st.divider()
    if is_kripto:
        st.caption("Veri: Binance (gerçek zamanlı, anahtar gerekmez). Endeks = BTC.")
    else:
        st.caption("Veri: yfinance (~15 dk gecikmeli, son kapanmış 4h bar). "
                   "Stop/seviye/pozisyonu grafikte sen belirlersin.")

ad = "Kripto" if is_kripto else "BIST"
if mode_code == "A":
    st.title(f"📈 {ad} A-Modu — Trend Takibi")
    st.caption("Güçlü yükseliş trendinde, devam edebilecek varlıklar. "
               "Yatırım tavsiyesi değildir; emir anında borsadan canlı fiyat teyit et.")
else:
    st.title(f"📉 {ad} B-Modu — Dip Dönüş")
    st.caption("Düşmüş, tekrar yükselebilecek varlıklar. "
               "Yatırım tavsiyesi değildir; emir anında borsadan canlı fiyat teyit et.")

# --- DÜRÜST UYARI: bu bir fikir taramasidir, kanitlanmis sinyal degildir ---
st.warning(
    "⚠️ **Bu bir fikir taramasıdır — kanıtlanmış bir 'al' sinyali DEĞİLDİR.** "
    "Geniş backtest (tüm evren + likit 300 + out-of-sample) bu stratejinin sağlam, "
    "kalıcı bir edge taşımadığını gösterdi; görünen geçmiş başarı büyük ölçüde piyasanın "
    "kendi yükselişiydi. Çıkan hisseleri otomatik 'al' olarak görme — grafik, haber ve "
    "kendi yorumunla karar ver. Bu piyasada al-tut çoğu aktif stratejiyi geçti."
)

scan_key = f"{varlik} | {mode_label}" + ("" if is_kripto else f" | {evren}")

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
            # Evren secimi: likit 300 (varsayilan) -> bist300.txt; yoksa tüm BIST
            tickers_file = "tickers.txt"
            if evren == "Likit 300":
                if os.path.exists("bist300.txt"):
                    tickers_file = "bist300.txt"
                else:
                    st.warning("`bist300.txt` bulunamadı; tüm BIST taranıyor. "
                               "Likit listeyi oluşturmak için: `python3 top_universe.py 300 bist300.txt`")
            # alinabilir + temel: KALITE süzgeci açık (kârlı + faaliyet marjı >= 0)
            # BIST'te stop/lot cikarildi -> sermaye/risk/hedef/stop_atr GECILMEZ.
            cfg = s.Config(interval="4h", min_score=int(min_score), mode=mode_code,
                           alinabilir=True, temel=True,
                           workers=int(workers), use_cache=False)
            df = s.tara_alinabilir(cfg, tickers_file, "exclusions.txt", progress=cb)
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
        st.success(f"{len(df)} aday  —  {st.session_state.get('scan_key','')}  —  "
                   f"tarama {st.session_state.get('zaman','')}")
        st.dataframe(df, width="stretch", hide_index=True)
        if is_kripto:
            st.info(
                f"**stop** = zarar-kes.  **min_kar** = +%{hedef:g} TABAN (satış değil; oraya gelince "
                f"stopu yukarı çek ve fiyat tepe yaptıkça sürükle — trailing).  "
                f"**lot/miktar/tutar** = sabit %{risk:g} riske göre öneri."
            )
        else:
            st.info(
                "**Temiz evren listesi** (kapılardan geçti: likit + uzun vade yukarı + piyasa "
                "rejimi + makul oynaklık `atr_pct`).  "
                "⚠️ **Skora göre sıralama yapma** — backtest skorun edge taşımadığını, hatta ters "
                "çalıştığını gösterdi.  `asiri_satim=1` olanlar gerçek dip; yüksek RSI'lılar zaten "
                "uzamış (geç giriş).  **Stop / seviye / pozisyonu grafikte SEN belirle.**"
            )
        st.caption("Bunlar 'al' sinyali değil, araştırılacak adaylardır. Karar senin: "
                   "grafiğe bak (destek/direnç + formasyon), haber/bilanço kontrol et, "
                   "emir anında canlı fiyata göre karar ver.")
else:
    st.info("Soldan ayarları seç, sonra **TARA** butonuna bas.")