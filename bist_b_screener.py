#!/usr/bin/env python3
"""
BIST B-Modu Dip Donus Tarayici
================================
Dusmus, asiri satilmis ve donuse gecen BIST hisselerini tarar.
Strateji: ortalamaya donus (mean-reversion). 4 saatlik varsayilan.

Boyutlar (skor 0-5):  asiri satim | donus tetigi | hacim | VWAP donusu | rolatif guc
Kapilar (filtre):     ADX (dusen bicak degil) | likidite | gunluk yapi (serbest dusus degil)
Yumusak filtre:       XU100 piyasa rejimi

Veri kaynagi: yfinance (ucretsiz). Indikatorler elle hesaplanir (kirilgan bagimlilik yok).
Bagimliliklar: pandas, numpy, yfinance

NOT (kapanmis bar): Indikatorler yalnizca KAPANMIS son bara gore hesaplanir; henuz
olusan (forming) mum atilir. Boylece ayni gun icinde tarama tekrarlanabilir olur ve
backtest ile tutarli kalir (look-ahead yok).

Kullanim:
    python bist_b_screener.py --interval 4h --min-score 3 --tickers tickers.txt
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("Hata: yfinance kurulu degil. Kur: pip install yfinance pandas numpy")
    sys.exit(1)


# ============================================================
# AYARLAR
# ============================================================
@dataclass
class Config:
    interval: str = "4h"            # "4h" veya "1d"
    rsi_len: int = 14
    bb_len: int = 20
    bb_mult: float = 2.6
    ema_len: int = 50               # gerilme EMA'si
    stretch_pct: float = 0.03       # EMA altinda en az %3 gerilme
    vol_len: int = 20
    vol_mult: float = 1.3
    adx_len: int = 14
    adx_strong: float = 30.0        # bunun ustu + eksi DI baskinsa = guclu dusus
    rs_lookback: int = 10           # rolatif guc bar sayisi
    min_turnover_tl: float = 15_000_000.0   # min ort. islem hacmi (TL/bar)
    htf_ema_len: int = 200          # gunluk yapi EMA'si
    htf_factor: float = 0.95        # gunluk kapanis >= EMA200 * bu
    vol_floor_pct: float = 1.5      # ATR/fiyat alt sinir (% — 4h olcek; bu altinda cok durgun)
    vol_ceil_pct: float = 5.0       # ATR/fiyat ust sinir (% — 4h olcek; bu ustunde cok oynak/whipsaw)
    index_symbol: str = "XU100.IS"  # BIST 100
    min_score: int = 3
    mode: str = "B"                 # "B" = dip donus, "A" = trend takibi
    top: int = 0                    # >0 ise: esik gozetmeksizin en iyi N hisseyi goster
    temel: bool = False             # True ise: en iyi adaylara temel/kalite suzgeci uygula
    alinabilir: bool = False        # True ise: sabit sayi yerine sadece mantikli/alinabilir olanlar
    stop_atr: float = 2.0           # stop = fiyat - stop_atr * ATR
    hedef_pct: float = 5.0          # hedef = fiyat * (1 + hedef_pct/100)
    sermaye: float = 0.0            # >0 ise: pozisyon (lot/tutar) onerisi hesaplar
    risk_pct: float = 1.0           # islem basina sermayenin yuzde kaci riske atilir
    workers: int = 8
    limit: int = 0                  # 0 = hepsi (test icin sinirla)
    cache_dir: str = ".cache_bist"
    use_cache: bool = True

    # turetilmis
    intraday_fetch_interval: str = field(init=False)
    intraday_fetch_period: str = field(init=False)

    def __post_init__(self):
        if self.interval == "4h":
            self.intraday_fetch_interval = "1h"   # 1h cekip 4h'a resample
            self.intraday_fetch_period = "180d"
        elif self.interval == "1d":
            self.intraday_fetch_interval = "1d"
            self.intraday_fetch_period = "2y"
        else:
            raise ValueError("interval yalnizca '4h' veya '1d' olabilir")


log = logging.getLogger("bist")


# ============================================================
# INDIKATOR MATEMATIGI (elle, Wilder yumusatmali)
# ============================================================
def _wilder(s: pd.Series, period: int) -> pd.Series:
    """Wilder yumusatmasi (RMA) ~ ewm(alpha=1/period)."""
    return s.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(s: pd.Series, period: int) -> pd.Series:
    return s.rolling(period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = _wilder(gain, period)
    avg_loss = _wilder(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def bollinger(close: pd.Series, period: int, mult: float):
    mid = sma(close, period)
    std = close.rolling(period).std(ddof=0)
    return mid, mid + mult * std, mid - mult * std


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def true_range(high, low, close) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def atr(high, low, close, period=14) -> pd.Series:
    return _wilder(true_range(high, low, close), period)


def dmi_adx(high, low, close, period=14):
    """Wilder DMI/ADX. Donus: (+DI, -DI, ADX)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index
    )
    atr_ = _wilder(true_range(high, low, close), period).replace(0.0, np.nan)
    plus_di = 100.0 * _wilder(plus_dm, period) / atr_
    minus_di = 100.0 * _wilder(minus_dm, period) / atr_
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_ = _wilder(dx, period)
    return plus_di, minus_di, adx_


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).fillna(0.0).cumsum()


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Gun ici (gunluk sifirlanan) VWAP."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = tp * df["Volume"]
    day = pd.Index(df.index.date)
    cum_pv = pv.groupby(day).cumsum()
    cum_v = df["Volume"].groupby(day).cumsum().replace(0.0, np.nan)
    return cum_pv / cum_v


# ============================================================
# MUM FORMASYONLARI (boga donus)
# ============================================================
def candle_patterns(df: pd.DataFrame) -> pd.Series:
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)

    hammer = (body > 0) & (lower_wick >= 2.0 * body) & (upper_wick <= body)

    bull_engulf = (
        (c.shift(1) < o.shift(1)) & (c > o) & (c >= o.shift(1)) & (o <= c.shift(1))
    )

    bar1_red = (c.shift(2) < o.shift(2)) & (
        (o.shift(2) - c.shift(2)) > (h.shift(2) - l.shift(2)) * 0.5
    )
    star_small = (c.shift(1) - o.shift(1)).abs() < (h.shift(1) - l.shift(1)) * 0.3
    bar3_green = (c > o) & (c > (o.shift(2) + c.shift(2)) / 2.0)
    morning_star = bar1_red & star_small & bar3_green

    return (hammer | bull_engulf | morning_star).fillna(False)


def support_resistance(daily: pd.DataFrame, price: float,
                       lookback: int = 120, wing: int = 3) -> tuple:
    """Pivot (swing) tabanli en yakin destek/direnc.

    - Pivot tepe: bir barin HIGH'i, solundaki ve sagindaki `wing` barin hepsinden yuksek.
    - Pivot dip : bir barin LOW'u, solundaki ve sagindaki `wing` barin hepsinden dusuk.
    - Destek  = fiyatin ALTINDAKI en yakin pivot dip.
    - Direnc  = fiyatin USTUNDEKI en yakin pivot tepe.
    Doner: (destek, direnc) — bulunamayan taraf None.
    NOT: Bu bir HARITA bilgisidir, donus garantisi degildir.
    """
    if daily is None or len(daily) < (2 * wing + 5) or not np.isfinite(price) or price <= 0:
        return None, None
    d = daily.tail(lookback)
    h = d["High"].to_numpy(dtype=float)
    l = d["Low"].to_numpy(dtype=float)
    n = len(d)
    piv_hi, piv_lo = [], []
    for i in range(wing, n - wing):
        win_h = h[i - wing: i + wing + 1]
        win_l = l[i - wing: i + wing + 1]
        if np.isfinite(h[i]) and h[i] == np.nanmax(win_h):
            piv_hi.append(h[i])
        if np.isfinite(l[i]) and l[i] == np.nanmin(win_l):
            piv_lo.append(l[i])
    altta = [p for p in piv_lo if p < price]
    ustte = [p for p in piv_hi if p > price]
    destek = max(altta) if altta else None
    direnc = min(ustte) if ustte else None
    return destek, direnc


# ============================================================
# VERI CEKME
# ============================================================
_TICKER_RE = re.compile(r"[A-Z0-9]{1,12}")


def normalize_ticker(raw: str) -> Optional[str]:
    """ 'BIST:AHGAZ', 'AHGAZ', 'AHGAZ.IS', '###Bolum' -> 'AHGAZ.IS' / None """
    t = raw.strip().upper()
    if not t or t.startswith("#"):
        return None
    if ":" in t:
        t = t.split(":", 1)[1].strip()
    base = t[:-3] if t.endswith(".IS") else t
    if not _TICKER_RE.fullmatch(base):
        return None
    return base + ".IS"


def _cache_path(cfg: Config, ticker: str, kind: str) -> str:
    today = datetime.now().strftime("%Y%m%d")
    safe = ticker.replace(".", "_")
    return os.path.join(cfg.cache_dir, f"{safe}_{kind}_{cfg.interval}_{today}.parquet")


def fetch_history(cfg: Config, ticker: str, daily: bool, retries: int = 2) -> Optional[pd.DataFrame]:
    """Tek hisse icin OHLCV. daily=True ise gunluk yapi verisi."""
    interval = "1d" if daily else cfg.intraday_fetch_interval
    period = "2y" if daily else cfg.intraday_fetch_period
    kind = "daily" if daily else "intraday"

    if cfg.use_cache:
        cp = _cache_path(cfg, ticker, kind)
        if os.path.exists(cp):
            try:
                return pd.read_parquet(cp)
            except Exception:
                pass

    for attempt in range(retries + 1):
        try:
            df = yf.download(
                ticker, period=period, interval=interval,
                auto_adjust=True, progress=False, threads=False,
            )
            if df is None or df.empty:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if cfg.use_cache:
                try:
                    os.makedirs(cfg.cache_dir, exist_ok=True)
                    df.to_parquet(_cache_path(cfg, ticker, kind))
                except Exception:
                    pass
            return df
        except Exception as e:
            if attempt < retries:
                time.sleep(1.0 + attempt)
            else:
                log.debug("%s veri hatasi: %s", ticker, e)
                return None
    return None


def resample_4h(df: pd.DataFrame, drop_forming: bool = True) -> pd.DataFrame:
    """1 saatlik veriyi 4 saatlik mumlara cevirir.

    drop_forming=True ise henuz KAPANMAMIS (olusan) son 4h mumunu atar. Bu mum her
    dakika degistigi icin sinyalleri oynatir ve bir tur look-ahead yaratir; atinca
    sonuclar ayni 4h penceresi boyunca tekrarlanabilir olur ve backtest ile tutar.
    """
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample("4h").agg(agg).dropna(subset=["Open", "Close"])
    out = out[out["Volume"] > 0]
    if drop_forming and len(out) > 0:
        last_ts = out.index[-1]
        try:
            now = (pd.Timestamp.now(tz=last_ts.tz) if last_ts.tz is not None
                   else pd.Timestamp.now())
            # bar [last_ts, last_ts+4h) ; kapanmissa now >= last_ts+4h
            if now < last_ts + pd.Timedelta(hours=4):
                out = out.iloc[:-1]
        except Exception:
            # emin degilsek guvenli tarafta kal: son bari at
            out = out.iloc[:-1]
    return out


def _drop_forming_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Henuz kapanmamis (bugune ait) gunluk bari atar. interval='1d' modunda
    sinyal bari da gunluk oldugu icin canli/oynak bugunku bari elemek gerekir."""
    if df is None or len(df) == 0:
        return df
    last_ts = df.index[-1]
    try:
        today = (pd.Timestamp.now(tz=last_ts.tz).normalize()
                 if last_ts.tz is not None else pd.Timestamp.now().normalize())
        if last_ts.normalize() >= today:
            return df.iloc[:-1]
    except Exception:
        pass
    return df


# ============================================================
# ANALIZ CEKIRDEGI (saf hesap — agdan bagimsiz, test edilebilir)
# ============================================================
def align_daily_to_bars(daily_close: pd.Series, bars: pd.DatetimeIndex) -> Optional[pd.Series]:
    """Gunluk endeks kapanisini 4h bar zaman eksenine tarih bazinda hizalar (ffill).
    XU100'un saatlik verisi Yahoo'da guvenilmez; gunluk veri ile rolatif guc icin kullanilir."""
    try:
        d = daily_close.dropna().copy()
        if d.empty:
            return None
        di = pd.DatetimeIndex(d.index)
        if di.tz is not None:
            di = di.tz_localize(None)
        d.index = di.normalize()
        d = d[~d.index.duplicated(keep="last")].sort_index()
        bi = pd.DatetimeIndex(bars)
        key = (bi.tz_localize(None) if bi.tz is not None else bi).normalize()
        aligned = d.reindex(key, method="ffill")
        return pd.Series(aligned.values, index=bars)
    except Exception:
        return None


def analyze(cfg: Config, ticker: str, intraday: pd.DataFrame, daily: pd.DataFrame,
            idx_intraday: pd.DataFrame, idx_daily: pd.DataFrame) -> Optional[dict]:
    df = intraday
    min_bars = max(cfg.ema_len, cfg.bb_len, cfg.adx_len * 2) + 5
    if df is None or len(df) < min_bars:
        return None

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    rsi_v = rsi(c, cfg.rsi_len)
    _, _, bb_low = bollinger(c, cfg.bb_len, cfg.bb_mult)
    ema_v = ema(c, cfg.ema_len)
    _, _, hist = macd(c)
    plus_di, minus_di, adx_v = dmi_adx(h, l, c, cfg.adx_len)
    atr_v = atr(h, l, c, cfg.adx_len)
    vol_avg = sma(v, cfg.vol_len)
    bull = candle_patterns(df)

    last = -1

    # --- ASAMA 1: yeterince dusmus mu (RSI <=30 gordu, simdi >45'e cikti) ---
    was_oversold = rsi_v.tail(10).min() <= 30.0
    rsi_recovered = rsi_v.iloc[last] > 45.0
    rsi_cond = bool(was_oversold and rsi_recovered)

    bb_tagged = (l - bb_low).tail(5).min() <= 0.0
    bb_cond = bool(bb_tagged and c.iloc[last] > bb_low.iloc[last])

    stretched = bool(
        c.iloc[last] < ema_v.iloc[last]
        and (ema_v.iloc[last] - c.iloc[last]) / ema_v.iloc[last] > cfg.stretch_pct
    )
    oversold_dim = int(rsi_cond or bb_cond)

    # --- ASAMA 2: donuyor mu (fiyat-aksiyon teyidi) ---
    close_break = bool(c.iloc[last] > h.iloc[last - 1])   # onceki barin tepesini asarak kapatti
    bull_candle = bool(bull.iloc[last])                   # boga donus mumu (cekic/yutan/sabah yildizi)
    reversal_dim = int(close_break or bull_candle)

    # --- diger boyutlar ---
    vol_confirm = bool(v.iloc[last] > vol_avg.iloc[last] * cfg.vol_mult)
    vol_dim = int(vol_confirm)

    # --- DIP YAPISI (4h-uygun, VWAP yerine): higher-low + yukari kapanis ---
    higher_low = bool(l.iloc[last] > l.iloc[last - 1])    # daha yuksek dip = dusus tukeniyor
    up_close = bool(c.iloc[last] > c.iloc[last - 1])
    dip_yapisi_dim = int(higher_low and up_close)

    # rolatif guc (XU100'e gore) — once saatlik, yoksa gunluk endeksten hizala
    rs_dim = 0
    rs_val = np.nan
    idx_c = None
    if idx_intraday is not None and len(idx_intraday) > cfg.rs_lookback:
        idx_c = idx_intraday["Close"].reindex(c.index).ffill()
    elif idx_daily is not None and len(idx_daily) > cfg.rs_lookback:
        idx_c = align_daily_to_bars(idx_daily["Close"], c.index)
    if idx_c is not None:
        ratio = c / idx_c.replace(0.0, np.nan)
        if len(ratio.dropna()) > cfg.rs_lookback:
            rs_val = ratio.iloc[last]
            prev = ratio.iloc[last - cfg.rs_lookback]
            rs_dim = int(pd.notna(rs_val) and pd.notna(prev) and rs_val > prev)

    # ===== A MODU (trend takibi) boyutlari =====
    ema20 = ema(c, 20)
    ema50 = ema_v if cfg.ema_len == 50 else ema(c, 50)
    trend_dim = int(c.iloc[last] > ema20.iloc[last] and ema20.iloc[last] > ema50.iloc[last])
    momentum_dim = int(rsi_v.iloc[last] > 55.0 and hist.iloc[last] > 0)
    adx_guc_dim = int(adx_v.iloc[last] > 25.0 and plus_di.iloc[last] > minus_di.iloc[last])

    # --- KAPILAR / ortak ---
    strong_downtrend = bool(adx_v.iloc[last] > cfg.adx_strong and minus_di.iloc[last] > plus_di.iloc[last])
    turnover = c * v
    avg_turnover = sma(turnover, cfg.vol_len).iloc[last]
    liq_ok = bool(pd.notna(avg_turnover) and avg_turnover >= cfg.min_turnover_tl)

    # --- volatilite kapisi: ATR/fiyat banti (cok durgun ve cok vahsi disarida) ---
    atr_pct = (float(atr_v.iloc[last] / c.iloc[last] * 100)
               if (pd.notna(atr_v.iloc[last]) and c.iloc[last] > 0) else np.nan)
    vol_ok = bool(pd.notna(atr_pct) and cfg.vol_floor_pct <= atr_pct <= cfg.vol_ceil_pct)

    structure_ok = False
    if daily is not None and len(daily) >= 30:
        d_ema = ema(daily["Close"], cfg.htf_ema_len).iloc[-1]
        d_close = daily["Close"].iloc[-1]
        structure_ok = bool(pd.notna(d_ema) and d_close > d_ema * cfg.htf_factor)

    # piyasa rejimi (yumusak)
    regime_ok = False
    if idx_daily is not None and len(idx_daily) >= 50:
        ix_ema = ema(idx_daily["Close"], 50).iloc[-1]
        regime_ok = bool(pd.notna(ix_ema) and idx_daily["Close"].iloc[-1] > ix_ema)

    # destek / direnc (gunluk pivotlardan; 4h yoksa eldeki barlardan)
    fiyat_now = float(c.iloc[last])
    sr_src = daily if (daily is not None and len(daily) >= 30) else df
    destek, direnc = support_resistance(sr_src, fiyat_now)

    # 52 hafta konumu: 0 = yillik dip, 100 = yillik zirve
    yil_konum = None
    if daily is not None and len(daily) >= 60:
        d52 = daily.tail(252)
        hi52 = float(d52["High"].max()); lo52 = float(d52["Low"].min())
        if np.isfinite(hi52) and np.isfinite(lo52) and hi52 > lo52:
            yil_konum = round(min(max((fiyat_now - lo52) / (hi52 - lo52) * 100, 0), 100), 0)

    base = {
        "ticker": ticker.replace(".IS", ""),
        "fiyat": round(float(c.iloc[last]), 2),
        "yil_konum": yil_konum,
        "destek": round(destek, 2) if destek else None,
        "direnc": round(direnc, 2) if direnc else None,
        "destek_%": round((fiyat_now / destek - 1) * 100, 1) if destek else None,
        "direnc_%": round((direnc / fiyat_now - 1) * 100, 1) if direnc else None,
        "rejim_ok": int(regime_ok),
        "rolatif_guc": rs_dim,
        "rsi": round(float(rsi_v.iloc[last]), 1) if pd.notna(rsi_v.iloc[last]) else None,
        "adx": round(float(adx_v.iloc[last]), 1) if pd.notna(adx_v.iloc[last]) else None,
        "atr": round(float(atr_v.iloc[last]), 4) if pd.notna(atr_v.iloc[last]) else float("nan"),
        "atr_pct": round(atr_pct, 1) if pd.notna(atr_pct) else None,
        "ort_hacim_tl": int(avg_turnover) if pd.notna(avg_turnover) else 0,
        "tarih": str(df.index[last]),
    }
    if cfg.mode == "A":
        score = trend_dim + momentum_dim + adx_guc_dim + vol_dim + rs_dim
        qualified = bool(liq_ok and structure_ok)        # A: likit + gunluk uptrend
        base.update({
            "skor": score, "uygun": int(qualified),
            "trend": trend_dim, "momentum": momentum_dim, "adx_guc": adx_guc_dim,
            "hacim": vol_dim,
        })
    else:  # B modu
        score = oversold_dim + reversal_dim + vol_dim + dip_yapisi_dim + rs_dim
        qualified = bool((not strong_downtrend) and liq_ok and structure_ok and regime_ok and vol_ok)
        base.update({
            "skor": score, "uygun": int(qualified),
            "asiri_satim": oversold_dim, "donus_tetigi": reversal_dim,
            "hacim": vol_dim, "dip_yapisi": dip_yapisi_dim, "mum": int(bull_candle),
        })
    return base


# ============================================================
# ORKESTRA
# ============================================================
def load_universe(path: str) -> list[str]:
    if not os.path.exists(path):
        log.error("Hisse listesi bulunamadi: %s", path)
        log.error("TradingView 'BIST Tumu' listeni disa aktarip bu dosyaya yapistir "
                  "(her satira bir sembol).")
        sys.exit(1)
    # Format-bagimsiz: tek satir / cok satir / virgullu TradingView disa aktarimi
    # (or. "###BIST,BIST:AKBNK,BIST:GARAN,..."). Gecersiz parcalar elenir.
    tokens: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            tokens.extend(line.replace(";", ",").split(","))
    raw = [normalize_ticker(tok) for tok in tokens]
    tickers = sorted({t for t in raw if t})
    return tickers


def load_exclusions(path: str) -> set[str]:
    """Tedbir/VBTS listesi vb. — taranmayacak hisseler."""
    if not path or not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {normalize_ticker(x) for x in f if normalize_ticker(x)}


def worker(cfg: Config, ticker: str, idx_intraday, idx_daily) -> Optional[dict]:
    try:
        intraday = fetch_history(cfg, ticker, daily=False)
        if intraday is None:
            return None
        if cfg.interval == "4h":
            intraday = resample_4h(intraday)            # kapanmamis 4h mumu atilir
        else:  # 1d: sinyal bari da gunluk -> kapanmamis bugunku bari at
            intraday = _drop_forming_daily(intraday)
        daily = fetch_history(cfg, ticker, daily=True)
        return analyze(cfg, ticker, intraday, daily, idx_intraday, idx_daily)
    except Exception as e:
        log.debug("%s analiz hatasi: %s", ticker, e)
        return None


def fetch_fundamentals(ticker: str, retries: int = 1) -> dict:
    """yfinance temel veri: EPS (kar), kar marji, piyasa degeri. Hatada None doner."""
    for a in range(retries + 1):
        try:
            tk = yf.Ticker(ticker)
            info = tk.info or {}
            # sonraki bilanco tarihine kac gun var (bilinmiyorsa None)
            bilanco_gun = None
            try:
                cal = tk.calendar
                dates = None
                if isinstance(cal, dict):
                    dates = cal.get("Earnings Date")
                elif cal is not None and hasattr(cal, "loc") and "Earnings Date" in getattr(cal, "index", []):
                    dates = list(cal.loc["Earnings Date"])
                if dates:
                    if not isinstance(dates, (list, tuple)):
                        dates = [dates]
                    today = pd.Timestamp.now().normalize()
                    fut_days = []
                    for d in dates:
                        ts = pd.Timestamp(d)
                        if ts.tzinfo is not None:
                            ts = ts.tz_localize(None)
                        delta = (ts.normalize() - today).days
                        if delta >= 0:
                            fut_days.append(delta)
                    if fut_days:
                        bilanco_gun = min(fut_days)
            except Exception:
                pass
            return {
                "eps": info.get("trailingEps"),
                "kar_marji": info.get("profitMargins"),
                "piyasa_degeri": info.get("marketCap"),
                "bilanco_gun": bilanco_gun,
            }
        except Exception:
            if a < retries:
                time.sleep(0.5)
    return {"eps": None, "kar_marji": None, "piyasa_degeri": None, "bilanco_gun": None}


def run(cfg: Config, tickers_path: str, exclude_path: str, out_path: str):
    tickers = load_universe(tickers_path)
    exclusions = load_exclusions(exclude_path)
    if exclusions:
        before = len(tickers)
        tickers = [t for t in tickers if t not in exclusions]
        log.info("Tedbir/haric liste: %d hisse elendi.", before - len(tickers))
    if cfg.limit:
        tickers = tickers[: cfg.limit]
    log.info("%d hisse taranacak (zaman dilimi: %s).", len(tickers), cfg.interval)

    # endeks verisini bir kez cek
    log.info("Endeks verisi cekiliyor (%s)...", cfg.index_symbol)
    idx_intraday = fetch_history(cfg, cfg.index_symbol, daily=False)
    if idx_intraday is not None:
        idx_intraday = (resample_4h(idx_intraday) if cfg.interval == "4h"
                        else _drop_forming_daily(idx_intraday))
    idx_daily = fetch_history(cfg, cfg.index_symbol, daily=True)

    results: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futures = {ex.submit(worker, cfg, t, idx_intraday, idx_daily): t for t in tickers}
        for fut in as_completed(futures):
            done += 1
            if done % 25 == 0 or done == len(tickers):
                log.info("Ilerleme: %d/%d", done, len(tickers))
            r = fut.result()
            if r:
                results.append(r)

    if not results:
        log.warning("Hic sonuc bulunamadi. Hisse listesini / internet baglantisini kontrol et.")
        return

    df = pd.DataFrame(results)
    df = df.sort_values(["skor", "ort_hacim_tl"], ascending=[False, False]).reset_index(drop=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info("Tum sonuclar yazildi: %s (%d hisse)", out_path, len(df))

    # konsol ozeti
    if cfg.top > 0 or cfg.alinabilir:
        need_temel = cfg.temel or cfg.alinabilir

        if cfg.alinabilir:
            # SADECE mantikli/alinabilir: kapilari gecmis + skoru yeterli adaylar
            cand = df[(df["uygun"] == 1) & (df["skor"] >= cfg.min_score)].copy()
        elif cfg.temel:
            cand = df.head(min(cfg.top * 2, len(df))).copy()   # tampon (zarar edeni eleyince ~N kalsin)
        else:
            cand = df.head(cfg.top).copy()

        if need_temel and len(cand):
            log.info("Temel veri cekiliyor (%d aday)...", len(cand))
            funds = {}
            with ThreadPoolExecutor(max_workers=min(cfg.workers, 4)) as ex:
                fut = {ex.submit(fetch_fundamentals, t + ".IS"): t for t in cand["ticker"]}
                for f in as_completed(fut):
                    funds[fut[f]] = f.result()
            cand["eps"] = cand["ticker"].map(lambda t: funds.get(t, {}).get("eps"))
            cand["kar_marji"] = cand["ticker"].map(lambda t: funds.get(t, {}).get("kar_marji"))
            eps_pos = cand["eps"].apply(lambda e: isinstance(e, (int, float)) and e > 0)
            marj_ok = cand["kar_marji"].apply(lambda m: (not isinstance(m, (int, float))) or m >= 0)

            if cfg.alinabilir:
                onceki = len(cand)
                cand = cand[eps_pos & marj_ok]   # kesin karli + faaliyet marji eksi degil
                log.info("Temel suzgec: %d adaydan %d'i kaldi (karli + marj>=0).", onceki, len(cand))
            else:
                cand = cand[cand["eps"].apply(lambda e: not (isinstance(e, (int, float)) and e <= 0))]
            cand["temel"] = cand["eps"].apply(
                lambda e: "OK" if isinstance(e, (int, float)) and e > 0 else "?")
            cand["kar_marji"] = cand["kar_marji"].map(
                lambda m: f"{m*100:.1f}%" if isinstance(m, (int, float)) else "?")
            cand["eps"] = cand["eps"].map(
                lambda e: round(e, 2) if isinstance(e, (int, float)) else "?")

        topn = (cand if cfg.alinabilir else cand.head(cfg.top)).copy()

        if need_temel:
            cols = ["ticker", "fiyat", "skor", "uygun", "temel", "eps", "kar_marji",
                    "rsi", "adx"] + _dim_cols(cfg.mode)[:-1]
        else:
            cols = ["ticker", "fiyat", "skor", "uygun", "rsi", "adx"] + _dim_cols(cfg.mode)

        if topn.empty:
            print("\n" + "=" * 78)
            print("  Bugun olcutu gecen 'alinabilir' hisse YOK.")
            print("  Bu normal — temiz setup yoksa islem yapmamak da bir karardir.")
            print("  Daha genis bakmak istersen: --min-score 2  dene.")
            print("=" * 78 + "\n")
            return

        baslik = (f"ALINABILIR HISSELER  (kapi+temel suzgecli, skor>={cfg.min_score})"
                  if cfg.alinabilir else
                  f"EN IYI {len(topn)} HISSE" + (", temel suzgecli" if cfg.temel else ""))
        print("\n" + "=" * 78)
        print(f"  {baslik}  —  {len(topn)} hisse")
        print("=" * 78)
        print(topn[cols].to_string(index=False))
        print("=" * 78)
        print("  uygun=1 -> likidite/yapi/rejim kapilarini gecti.  temel=OK -> karli (eps>0).")
        print("  Stop/hedef/pozisyonu SEN belirle: grafige bak, destek/direnc + haber kontrol et.")
        print("=" * 78 + "\n")
        return

    # konsol ozeti: uygun + skor esigini gecenler
    shortlist = df[(df["uygun"] == 1) & (df["skor"] >= cfg.min_score)]
    print("\n" + "=" * 64)
    print(f"  KISA LISTE  (uygun + skor >= {cfg.min_score})  —  {len(shortlist)} hisse")
    print("=" * 64)
    if shortlist.empty:
        print("  Esigi gecen yok. --min-score dusurup tekrar dene (or. 2).")
    else:
        cols = ["ticker", "fiyat", "skor", "rsi", "adx", "rejim_ok"] + _dim_cols(cfg.mode)
        print(shortlist[cols].to_string(index=False))
    print("=" * 64)
    print("  NOT: Bu liste fikir uretir, karar vermez. Sonra: grafige gozle bak "
          "(simetrik ucgen vb.),\n        tedbir/VBTS kontrol et, haberlerine bak, "
          "ATR ile stop/pozisyon ayarla.")
    print("=" * 64 + "\n")


def _dim_cols(mode: str) -> list:
    return (["trend", "momentum", "adx_guc", "hacim", "rolatif_guc"] if mode == "A"
            else ["asiri_satim", "donus_tetigi", "hacim", "dip_yapisi", "rolatif_guc"])


def _build_alinabilir_df(cfg: Config, df: pd.DataFrame) -> pd.DataFrame:
    """Toplanmis ham sonuc df'ini -> alinabilir + risk sutunlu gosterim df'ine cevirir (saf, test edilebilir)."""
    if df is None or df.empty:
        return pd.DataFrame()
    cand = df[(df["uygun"] == 1) & (df["skor"] >= cfg.min_score)].copy()
    if len(cand):
        funds = {}
        with ThreadPoolExecutor(max_workers=min(cfg.workers, 4)) as ex:
            fut = {ex.submit(fetch_fundamentals, t + ".IS"): t for t in cand["ticker"]}
            for f in as_completed(fut):
                funds[fut[f]] = f.result()
        cand["eps"] = cand["ticker"].map(lambda t: funds.get(t, {}).get("eps"))
        marj = cand["ticker"].map(lambda t: funds.get(t, {}).get("kar_marji"))
        eps_pos = cand["eps"].apply(lambda e: isinstance(e, (int, float)) and e > 0)
        marj_ok = marj.apply(lambda m: (not isinstance(m, (int, float))) or m >= 0)
        cand = cand[eps_pos & marj_ok].copy()
        cand["kar_marji"] = marj[cand.index].map(
            lambda m: round(m * 100, 1) if isinstance(m, (int, float)) else None)
        cand["eps"] = cand["eps"].map(lambda e: round(e, 2) if isinstance(e, (int, float)) else None)
        # bilanco tarihi: 7 gun ve daha yakin olanlari ELE (bilanco oncesi pozisyon = kumar)
        cand["bilanco_gun"] = cand["ticker"].map(lambda t: funds.get(t, {}).get("bilanco_gun"))
        yakin = cand["bilanco_gun"].apply(lambda g: isinstance(g, (int, float)) and g <= 7)
        n_elenen = int(yakin.sum())
        if n_elenen:
            log.info("Bilancoya <=7 gun kalan %d aday elendi: %s",
                     n_elenen, ", ".join(cand.loc[yakin, "ticker"]))
        cand = cand[~yakin].copy()
    if cand.empty:
        return pd.DataFrame()
    dims = _dim_cols(cfg.mode)
    show = ["ticker", "fiyat", "yil_konum", "destek", "direnc", "destek_%", "direnc_%",
            "bilanco_gun", "skor", "eps", "kar_marji", "rsi", "adx", "atr_pct"] + dims
    return cand[show].reset_index(drop=True)


def collect_results(cfg: Config, tickers_path: str, exclude_path: str, progress=None) -> pd.DataFrame:
    """Tum evreni tarar, ham sonuc DataFrame'i doner (skor sirali). progress(done,total) opsiyonel."""
    tickers = load_universe(tickers_path)
    exclusions = load_exclusions(exclude_path)
    if exclusions:
        tickers = [t for t in tickers if t not in exclusions]
    if cfg.limit:
        tickers = tickers[: cfg.limit]
    idx_intraday = fetch_history(cfg, cfg.index_symbol, daily=False)
    if idx_intraday is not None:
        idx_intraday = (resample_4h(idx_intraday) if cfg.interval == "4h"
                        else _drop_forming_daily(idx_intraday))
    idx_daily = fetch_history(cfg, cfg.index_symbol, daily=True)
    results = []
    done = 0
    total = len(tickers)
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futures = {ex.submit(worker, cfg, t, idx_intraday, idx_daily): t for t in tickers}
        for fut in as_completed(futures):
            done += 1
            if progress:
                progress(done, total)
            r = fut.result()
            if r:
                results.append(r)
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values(
        ["skor", "ort_hacim_tl"], ascending=[False, False]).reset_index(drop=True)


def tara_alinabilir(cfg: Config, tickers_path: str = "tickers.txt",
                    exclude_path: str = "exclusions.txt", progress=None) -> pd.DataFrame:
    """Arayuz icin: tarar + alinabilir suzgec + risk sutunlari -> gosterim df'i doner."""
    df = collect_results(cfg, tickers_path, exclude_path, progress=progress)
    return _build_alinabilir_df(cfg, df)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BIST B-Modu Dip Donus Tarayici")
    p.add_argument("--interval", choices=["4h", "1d"], default="4h")
    p.add_argument("--tickers", default="tickers.txt", help="Hisse listesi dosyasi")
    p.add_argument("--exclude", default="exclusions.txt", help="Tedbir/haric liste (opsiyonel)")
    p.add_argument("--min-score", type=int, default=3)
    p.add_argument("--mode", choices=["A", "B"], default="B",
                   help="B = dip donus (varsayilan), A = trend takibi")
    p.add_argument("--top", type=int, default=0, help="En iyi N hisseyi goster (esik gozetmez), or. 20")
    p.add_argument("--temel", action="store_true", help="En iyi adaylara temel/kalite suzgeci (zarar edeni ele)")
    p.add_argument("--alinabilir", action="store_true",
                   help="Sabit sayi yerine SADECE mantikli/alinabilir hisseler (kapi+karli+marj>=0, kac tane uyarsa)")
    p.add_argument("--stop-atr", type=float, default=2.0, help="Stop = fiyat - N*ATR (varsayilan 2)")
    p.add_argument("--hedef", type=float, default=5.0, help="Minimum kar tabani %% (varsayilan 5; satis degil, trailing baslangici)")
    p.add_argument("--sermaye", type=float, default=0.0, help="Toplam sermaye (TL) - pozisyon onerisi icin")
    p.add_argument("--risk", type=float, default=1.0, help="Islem basi risk yuzdesi (varsayilan 1)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="Test icin ilk N hisse")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
    )
    cfg = Config(
        interval=args.interval, min_score=args.min_score, mode=args.mode,
        top=args.top, temel=args.temel,
        alinabilir=args.alinabilir,
        stop_atr=args.stop_atr, hedef_pct=args.hedef, sermaye=args.sermaye, risk_pct=args.risk,
        workers=args.workers, limit=args.limit, use_cache=not args.no_cache,
    )
    out_path = args.out or f"bist_b_sonuc_{datetime.now():%Y%m%d_%H%M}.csv"
    run(cfg, args.tickers, args.exclude, out_path)


if __name__ == "__main__":
    main()