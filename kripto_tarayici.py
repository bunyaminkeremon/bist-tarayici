#!/usr/bin/env python3
"""
KRIPTO Tarayici (Binance spot, long-only)
=========================================
BIST araciyla AYNI B/A mantigi — indikatorler ve analyze() bist_b_screener'dan
aynen kullanilir (DRY). Sadece veri katmani (Binance) ve birkac uyarlama farkli:
  - Veri: Binance public API (anahtar gerekmez, GERCEKTEN guncel)
  - Endeks: BTC (rolatif guc BTC'ye gore)
  - Temel/tedbir YOK -> yerine likidite (24s hacim) filtresi
  - 7/24 acik

NOT: Bu modul Binance'e baglanir. Binance erisimin yoksa calismaz.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import bist_b_screener as s  # indikatorler + analyze + Config + _dim_cols

BINANCE = "https://api.binance.com"
# elenecekler: stablecoin'ler ve kaldiracli token'lar
STABLE = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "DAIUSDT", "USDPUSDT", "BUSDUSDT",
          "EURUSDT", "GBPUSDT", "AEURUSDT", "USTUSDT", "USD1USDT"}
LEV_SUFFIX = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")


def _get(path: str, params: dict = None, retries: int = 2):
    url = BINANCE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    last = None
    for a in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            if a < retries:
                time.sleep(1.0 + a)
    raise last


def kripto_evren(top_n: int = 120, min_hacim_usd: float = 5_000_000.0) -> list:
    """En likit USDT paritelerini (stablecoin/kaldiracli haric) 24s hacme gore siralar."""
    data = _get("/api/v3/ticker/24hr")
    rows = []
    for d in data:
        sym = d.get("symbol", "")
        if not sym.endswith("USDT") or sym in STABLE:
            continue
        if any(sym.endswith(x) for x in LEV_SUFFIX):
            continue
        try:
            qv = float(d.get("quoteVolume", 0) or 0)
        except (TypeError, ValueError):
            qv = 0.0
        if qv < min_hacim_usd:
            continue
        rows.append((sym, qv))
    rows.sort(key=lambda x: x[1], reverse=True)
    return [sym for sym, _ in rows[:top_n]]


def fetch_klines(symbol: str, interval: str, limit: int = 500):
    data = _get("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    if not data:
        return None
    df = pd.DataFrame(data, columns=[
        "t", "Open", "High", "Low", "Close", "Volume",
        "ct", "qv", "n", "tb", "tq", "ig"])
    df.index = pd.to_datetime(df["t"], unit="ms", utc=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = df[col].astype(float)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def _coin_worker(cfg, symbol, idx_4h, idx_daily):
    try:
        intr = fetch_klines(symbol, "4h", 500)
        if intr is None or len(intr) < 60:
            return None
        daily = fetch_klines(symbol, "1d", 400)
        return s.analyze(cfg, symbol.replace("USDT", ""), intr, daily, idx_4h, idx_daily)
    except Exception:
        return None


def _build_kripto_df(cfg, df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    cand = df[(df["uygun"] == 1) & (df["skor"] >= cfg.min_score)].copy()
    if cand.empty:
        return pd.DataFrame()
    cand["atr"] = pd.to_numeric(cand["atr"], errors="coerce")
    cand["stop"] = (cand["fiyat"] - cfg.stop_atr * cand["atr"]).round(6)
    cand["stop%"] = (cfg.stop_atr * cand["atr"] / cand["fiyat"] * 100).round(1)
    cand["min_kar"] = (cand["fiyat"] * (1 + cfg.hedef_pct / 100.0)).round(6)
    dims = s._dim_cols(cfg.mode)
    show = ["ticker", "fiyat", "skor", "rsi", "adx"] + dims + ["stop", "stop%", "min_kar"]
    if cfg.sermaye > 0:
        rt = cfg.sermaye * cfg.risk_pct / 100.0
        ps = (cand["fiyat"] - cand["stop"]).replace(0, np.nan)
        cand["miktar"] = (rt / ps).round(4)          # kripto: kesirli adet olabilir
        cand["tutar"] = (cand["miktar"] * cand["fiyat"]).round(0).apply(
            lambda x: int(x) if pd.notna(x) else 0)
        show += ["miktar", "tutar"]
    return cand[show].reset_index(drop=True)


def tara_kripto(cfg, top_n: int = 120, min_hacim_usd: float = 5_000_000.0, progress=None) -> pd.DataFrame:
    """Binance spot: en likit USDT coinlerini tarar, alinabilir + risk df'i doner."""
    syms = kripto_evren(top_n, min_hacim_usd)
    idx_4h = fetch_klines("BTCUSDT", "4h", 500)
    idx_daily = fetch_klines("BTCUSDT", "1d", 400)
    results = []
    done = 0
    total = len(syms)
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = {ex.submit(_coin_worker, cfg, sym, idx_4h, idx_daily): sym for sym in syms}
        for f in as_completed(futs):
            done += 1
            if progress:
                progress(done, total)
            r = f.result()
            if r:
                results.append(r)
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results).sort_values(
        ["skor", "ort_hacim_tl"], ascending=[False, False]).reset_index(drop=True)
    return _build_kripto_df(cfg, df)
