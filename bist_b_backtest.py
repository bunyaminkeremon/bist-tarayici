#!/usr/bin/env python3
"""
BIST Backtest — SKOR KATMANI (A / B modu)
=========================================
Tarayicidaki AYNI kurallari gecmis veride test eder ve skor katmanlarini
(3 / 4 / 5 ...) AYRI AYRI olcer: "skor arttikca edge artiyor mu?"

  B modu : dip donus / mean-reversion
  A modu : trend takibi

Skor = 0-5 boyut toplami. Kapilar (likidite / yapi / rejim / volatilite / [B'de] ADX)
skordan AYRIDIR; her katmanda ayni sekilde uygulanir. Bir bar yalnizca TEK katmana
girer (skor == k).

== DURUSTLUK NOTLARI ==
- Look-ahead YOK: sinyal bar t'de, giris t+1 ACILISINDA.
- Ayni barda stop+hedef -> KOTUMSER (stop).
- Maliyet: gidis-donus komisyon+kayma her islemde dusulur (varsayilan %0.4).
- SURVIVORSHIP BIAS var (delist olanlar yok) -> sonuclar IYIMSER.
- Yuksek skorlarda islem sayisi AZ -> gurultu; kucuk orneklem dikkatli yorumlanir.
- Giris-edge = (o katmanin sinyal barlari medyan ileri getirisi) - (tum barlar medyani).
  Cikis/pozisyon ayarindan bagimsiz; giris kuralinin saf degeri.
- Yapi/rejim kapilari 4h'da gunluk verinin EMA-yaklasimi ile temsil edilir (tarayici
  gunluk EMA kullaniyor; backtest 4h EMA ile esdeger uzunlukta yaklasir).
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace as dc_replace
from datetime import datetime

import numpy as np
import pandas as pd

import bist_b_screener as s  # ayni indikator matematigi + resample

log = logging.getLogger("backtest")


@dataclass
class BTConfig:
    interval: str = "4h"
    min_score: int = 3              # gosterilecek en dusuk katman (katmanlar: min_score..5)
    mode: str = "B"                 # "B" = dip donus, "A" = trend takibi
    start: str = ""                 # out-of-sample: yalnizca bu tarihten SONRAKI girisleri say (YYYY-MM-DD)
    end: str = ""                   # out-of-sample: yalnizca bu tarihten ONCEKI girisleri say (YYYY-MM-DD)
    use_candle: bool = True         # B-modu: mum formasyonu kosulu (False = formasyonsuz, donus=sadece kirilim)
    # tarayici parametreleri (ayni)
    rsi_len: int = 14
    bb_len: int = 20
    bb_mult: float = 2.6
    vol_len: int = 20
    vol_mult: float = 1.3
    adx_len: int = 14
    adx_strong: float = 30.0
    rs_lookback: int = 10
    min_turnover_tl: float = 15_000_000.0
    htf_factor: float = 0.95
    vol_floor_pct: float = 0.0       # ATR/fiyat alt sinir (%)  [TESHIS: band acik]
    vol_ceil_pct: float = 100.0      # ATR/fiyat ust sinir (%)  [TESHIS: band acik]
    # cikis kurallari
    stop_atr: float = 2.0
    stop_pct: float = 0.0          # >0 ise: SABIT yuzde stop (entry*(1-pct/100)); ATR stopu gormezden gelir
    target_atr: float = 3.0
    # destek/direnc filtresi (--sr)
    use_sr: bool = False
    sr_near_pct: float = 2.0       # B: destege en fazla %X ustunde
    sr_headroom_pct: float = 3.0   # A: dirence en az %X alan
    sr_wing: int = 3               # pivot kanat genisligi (look-ahead onlemek icin pivot +wing bar sonra "bilinir")
    sr_lookback: int = 120
    max_bars: int = 20
    atr_len: int = 14
    cost_roundtrip: float = 0.004
    # veri kalitesi / saglamlik
    min_price: float = 1.0
    max_atr_ratio: float = 0.35
    # veri
    index_symbol: str = "XU100.IS"
    workers: int = 3
    limit: int = 0
    use_cache: bool = True
    cache_dir: str = ".cache_bist_bt"

    @property
    def tiers(self) -> list[int]:
        return list(range(self.min_score, 6))   # min_score=3 -> [3,4,5]

    @property
    def htf_len(self) -> int:
        return 400 if self.interval == "4h" else 200

    @property
    def regime_len(self) -> int:
        return 100 if self.interval == "4h" else 50   # ~50 gunluk EMA esdegeri (rejim kapisi)

    @property
    def fetch_interval(self) -> str:
        return "1h" if self.interval == "4h" else "1d"

    @property
    def fetch_period(self) -> str:
        return "729d" if self.interval == "4h" else "5y"


# ============================================================
# SINYAL — skor (0-5) + kapi (gate). Esik UYGULANMAZ; katmanlama disarida yapilir.
# ============================================================
def _sr_masks(df: pd.DataFrame, cfg: BTConfig):
    """Her bar icin (destege_yakin, alan_var) maskeleri — LOOK-AHEAD YOK.

    Pivot tepe/dip ancak sagindaki `wing` bar kapandiktan sonra "bilinir";
    bar t'de yalniz i <= t - wing pivotlari kullanilir (gercekte de boyle olurdu).
    destege_yakin: fiyatin ALTINDA destek var ve fiyat ona en fazla sr_near_pct ustunde.
    alan_var     : ustte direnc yok VEYA ilk direnc en az sr_headroom_pct uzakta.
    """
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    n = len(c)
    w = cfg.sr_wing
    near = np.zeros(n, dtype=bool)
    room = np.zeros(n, dtype=bool)
    if n < 2 * w + 5:
        return near, room
    # pivotlar: (olusum_index, fiyat)
    piv_hi, piv_lo = [], []
    for i in range(w, n - w):
        if np.isfinite(h[i]) and h[i] == np.nanmax(h[i - w: i + w + 1]):
            piv_hi.append((i, h[i]))
        if np.isfinite(l[i]) and l[i] == np.nanmin(l[i - w: i + w + 1]):
            piv_lo.append((i, l[i]))
    hi_k = lo_k = 0
    his, los = [], []   # bar t itibariyla "bilinen" pivotlar
    for t in range(n):
        while hi_k < len(piv_hi) and piv_hi[hi_k][0] <= t - w:
            his.append(piv_hi[hi_k]); hi_k += 1
        while lo_k < len(piv_lo) and piv_lo[lo_k][0] <= t - w:
            los.append(piv_lo[lo_k]); lo_k += 1
        px = c[t]
        if not np.isfinite(px) or px <= 0:
            continue
        cut = t - cfg.sr_lookback
        sup = [p for i_, p in los if i_ >= cut and p < px]
        res = [p for i_, p in his if i_ >= cut and p > px]
        if sup:
            near[t] = (px / max(sup) - 1.0) * 100.0 <= cfg.sr_near_pct
        if not res:
            room[t] = True
        else:
            room[t] = (min(res) / px - 1.0) * 100.0 >= cfg.sr_headroom_pct
    return near, room


def compute_signals(df: pd.DataFrame, idx_daily_close, cfg: BTConfig):
    # --- AB KESISIMI: ayni barda hem A hem B esigi geciyorsa sinyal ---
    if cfg.mode == "AB":
        a_score, a_gate, atr_v = compute_signals(df, idx_daily_close, dc_replace(cfg, mode="A"))
        b_score, b_gate, _ = compute_signals(df, idx_daily_close, dc_replace(cfg, mode="B"))
        both = ((a_score >= cfg.min_score) & a_gate &
                (b_score >= cfg.min_score) & b_gate).fillna(False)
        score = (both.astype(int) * 5)          # ikisi de gecerse skor=5 (en ust katmana dusin)
        gate_ok = pd.Series(True, index=df.index)
        return score.astype(int), gate_ok, atr_v

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    rsi_v = s.rsi(c, cfg.rsi_len)
    _, _, hist = s.macd(c)
    plus_di, minus_di, adx_v = s.dmi_adx(h, l, c, cfg.adx_len)
    vol_avg = s.sma(v, cfg.vol_len)
    atr_v = s.atr(h, l, c, cfg.atr_len)
    ema_htf = s.ema(c, cfg.htf_len)

    vol_dim = (v > vol_avg * cfg.vol_mult).fillna(False)

    # rolatif guc: GUNLUK endeks tarih bazinda 4h barlara hizalanir (4h endeks guvenilmez)
    idx_b = s.align_daily_to_bars(idx_daily_close, c.index) if idx_daily_close is not None else None
    if idx_b is not None:
        ratio = c / idx_b.replace(0.0, np.nan)
        rs_dim = (ratio > ratio.shift(cfg.rs_lookback)).fillna(False)
    else:
        rs_dim = pd.Series(False, index=c.index)

    liq_ok = (s.sma(c * v, cfg.vol_len) >= cfg.min_turnover_tl).fillna(False)
    structure_ok = (c > ema_htf * cfg.htf_factor).fillna(False)

    if cfg.mode == "A":
        ema20 = s.ema(c, 20)
        ema50 = s.ema(c, 50)
        trend_dim = ((c > ema20) & (ema20 > ema50)).fillna(False)
        momentum_dim = ((rsi_v > 55.0) & (hist > 0)).fillna(False)
        adx_guc_dim = ((adx_v > 25.0) & (plus_di > minus_di)).fillna(False)
        score = (trend_dim.astype(int) + momentum_dim.astype(int) + adx_guc_dim.astype(int)
                 + vol_dim.astype(int) + rs_dim.astype(int))
        gate_ok = (liq_ok & structure_ok).fillna(False)
        if cfg.use_sr:
            _, room = _sr_masks(df, cfg)
            gate_ok = gate_ok & pd.Series(room, index=df.index)   # A: dirence alan olmali
    else:
        # === B-MODU (tarayici ile birebir) ===
        _, _, bb_low = s.bollinger(c, cfg.bb_len, cfg.bb_mult)
        bull = s.candle_patterns(df)

        # asiri satim: RSI son 10 barda <=30 gordu VE simdi >45 (donus onayli)  |  veya Bollinger alt band reddi
        rsi_cond = ((rsi_v.rolling(10).min() <= 30) & (rsi_v > 45)).fillna(False)
        bb_cond = (((l - bb_low).rolling(5).min() <= 0) & (c > bb_low)).fillna(False)
        oversold = (rsi_cond | bb_cond).fillna(False)

        # donus tetigi: onceki barin tepesini asarak kapanis VEYA boga mum
        close_break = (c > h.shift(1)).fillna(False)
        if cfg.use_candle:
            reversal = (close_break | bull).fillna(False)
        else:
            reversal = close_break.fillna(False)   # formasyon kosulu kaldirildi

        # dip yapisi (VWAP yerine, 4h-uygun): higher-low + yukari kapanis
        dip_yapisi = ((l > l.shift(1)) & (c > c.shift(1))).fillna(False)

        score = (oversold.astype(int) + reversal.astype(int) + vol_dim.astype(int)
                 + dip_yapisi.astype(int) + rs_dim.astype(int))

        # --- KAPILAR ---
        strong_down = ((adx_v > cfg.adx_strong) & (minus_di > plus_di)).fillna(False)
        # volatilite bandi: ATR/fiyat vol_floor..vol_ceil arasi
        atr_pct = (atr_v / c.replace(0.0, np.nan) * 100.0)
        vol_band_ok = atr_pct.between(cfg.vol_floor_pct, cfg.vol_ceil_pct).fillna(False)
        # piyasa rejimi (SERT kapi): GUNLUK endeks > gunluk EMA50 (tarayici ile ayni),
        # tarih bazinda 4h barlara hizalanir (Yahoo'da 4h endeks verisi guvenilmez).
        regime_ok = pd.Series(True, index=c.index)        # endeks yoksa bloklamayalim
        if idx_daily_close is not None:
            ema50_d = s.ema(idx_daily_close, 50)
            ic_b = s.align_daily_to_bars(idx_daily_close, c.index)
            em_b = s.align_daily_to_bars(ema50_d, c.index)
            if ic_b is not None and em_b is not None:
                regime_ok = (ic_b > em_b).fillna(False)

        gate_ok = ((~strong_down) & liq_ok & structure_ok & regime_ok & vol_band_ok).fillna(False)
        if cfg.use_sr:
            near, _ = _sr_masks(df, cfg)
            gate_ok = gate_ok & pd.Series(near, index=df.index)   # B: destege yakin olmali

    return score.astype(int), gate_ok, atr_v


# ============================================================
# ISLEM SIMULASYONU (giris t+1 acilis; stop/hedef/zaman cikisi)
# ============================================================
def simulate_trades(ticker: str, df: pd.DataFrame, sig_mask: np.ndarray, atr_v: pd.Series, cfg: BTConfig, tier: int):
    o = df["Open"].to_numpy(); h = df["High"].to_numpy()
    l = df["Low"].to_numpy(); c = df["Close"].to_numpy()
    atr = atr_v.to_numpy(); times = df.index
    n = len(c)
    sig_pos = np.where(sig_mask)[0]
    trades = []
    cooldown = -1

    for pt in sig_pos:
        if pt <= cooldown:
            continue
        ep = pt + 1
        if ep >= n:
            continue
        a = atr[pt]; entry = o[ep]
        if not (np.isfinite(a) and np.isfinite(entry)) or a <= 0 or entry <= 0:
            continue
        if entry < cfg.min_price:
            continue
        if a / entry > cfg.max_atr_ratio:
            continue
        if cfg.stop_pct > 0:
            stop = entry * (1.0 - cfg.stop_pct / 100.0)   # SABIT %-stop
        else:
            stop = entry - cfg.stop_atr * a               # ATR stop
        if stop <= 0:
            continue
        target = entry + cfg.target_atr * a
        end = min(ep + cfg.max_bars, n - 1)
        exit_price = None; reason = None; xpos = None
        j = ep
        while j <= end:
            if l[j] <= stop:
                exit_price = stop; reason = "stop"; xpos = j; break
            if h[j] >= target:
                exit_price = target; reason = "hedef"; xpos = j; break
            j += 1
        if exit_price is None:
            xpos = end; exit_price = c[end]; reason = "zaman"
        net = (exit_price / entry - 1.0) - cfg.cost_roundtrip
        net = max(net, -1.0)
        trades.append(dict(
            ticker=ticker.replace(".IS", ""), skor=tier,
            giris_t=str(times[ep]), cikis_t=str(times[xpos]),
            giris=round(float(entry), 4), cikis=round(float(exit_price), 4),
            neden=reason, bar=int(xpos - ep + 1), getiri=float(net),
        ))
        cooldown = xpos
    return trades


def _fwd_returns(df: pd.DataFrame, cfg: BTConfig) -> np.ndarray:
    """Her bar icin ham ileri getiri (t+1 acilis -> max_bars sonra kapanis, net). Gecersiz = nan."""
    o = df["Open"].to_numpy(); c = df["Close"].to_numpy(); n = len(c)
    cost = cfg.cost_roundtrip; mb = cfg.max_bars
    fwd = np.full(n, np.nan)
    for i in range(n - 1):
        e = o[i + 1]; x = c[min(i + 1 + mb, n - 1)]
        if e > 0 and np.isfinite(e) and np.isfinite(x):
            ret = x / e - 1.0 - cost
            if -0.99 < ret < 10.0:
                fwd[i] = ret
    return fwd


def _window_mask(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """Tarih penceresi maskesi (out-of-sample). start/end bos ise hepsi True."""
    win = np.ones(len(index), dtype=bool)
    tz = getattr(index, "tz", None)
    if start:
        st = pd.Timestamp(start)
        if tz is not None and st.tz is None:
            st = st.tz_localize(tz)
        win &= np.asarray(index >= st)
    if end:
        e = pd.Timestamp(end)
        if tz is not None and e.tz is None:
            e = e.tz_localize(tz)
        win &= np.asarray(index <= e)
    return win


# ============================================================
# VERI
# ============================================================
def fetch_bt(cfg: BTConfig, ticker: str, retries: int = 2):
    if cfg.use_cache:
        cp = os.path.join(cfg.cache_dir,
                          f"{ticker.replace('.', '_')}_{cfg.interval}_{datetime.now():%Y%m%d}.parquet")
        if os.path.exists(cp):
            try:
                d = pd.read_parquet(cp)
                d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
                d = d.loc[:, ~pd.Index(d.columns).duplicated()]
                need = ["Open", "High", "Low", "Close", "Volume"]
                if all(x in d.columns for x in need):
                    return d[need]
            except Exception:
                pass
    import yfinance as yf
    for a in range(retries + 1):
        try:
            df = yf.download(ticker, period=cfg.fetch_period, interval=cfg.fetch_interval,
                             auto_adjust=True, progress=False, threads=False)
            if df is None or df.empty:
                return None
            # Sutunlari her zaman tek seviyeli + benzersiz yap (bazi tickerlar bozuk doner;
            # aksi halde df["High"] bir DataFrame olur ve gosterge hesaplari patlar).
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
            df = df.loc[:, ~pd.Index(df.columns).duplicated()]
            need = ["Open", "High", "Low", "Close", "Volume"]
            if not all(x in df.columns for x in need):
                return None
            df = df[need].dropna()
            if cfg.interval == "4h":
                df = s.resample_4h(df)
            if cfg.use_cache:
                try:
                    os.makedirs(cfg.cache_dir, exist_ok=True)
                    df.to_parquet(cp)
                except Exception:
                    pass
            return df
        except Exception as e:
            if a < retries:
                time.sleep(1.0 + a)
            else:
                log.debug("%s veri hatasi: %s", ticker, e)
                return None
    return None


def fetch_index_daily(cfg: BTConfig):
    """XU100 GUNLUK kapanis serisi (rejim + rolatif guc icin). 4h endeks Yahoo'da
    guvenilmez oldugu icin gunluk veri tarih bazinda 4h barlara hizalanir."""
    try:
        import yfinance as yf
        period = "729d" if cfg.interval == "4h" else "5y"
        d = yf.download(cfg.index_symbol, period=period, interval="1d",
                        auto_adjust=True, progress=False, threads=False)
        if d is None or d.empty:
            return None
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.loc[:, ~pd.Index(d.columns).duplicated()]
        if "Close" not in d.columns:
            return None
        return pd.to_numeric(d["Close"], errors="coerce").dropna()
    except Exception as e:
        log.debug("gunluk endeks hatasi: %s", e)
        return None


def benchmark_return(cfg: BTConfig) -> float:
    """XU100 al-tut getirisi (%). Saglam: gunluk veriyle, ilk/son gecerli kapanis."""
    try:
        import yfinance as yf
        period = "729d" if cfg.interval == "4h" else "5y"
        d = yf.download(cfg.index_symbol, period=period, interval="1d",
                        auto_adjust=True, progress=False, threads=False)
        if d is None or d.empty:
            return float("nan")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.loc[:, ~pd.Index(d.columns).duplicated()]
        if "Close" not in d.columns:
            return float("nan")
        c = pd.to_numeric(d["Close"], errors="coerce").dropna()
        if cfg.start or cfg.end:
            w = _window_mask(c.index, cfg.start, cfg.end)
            c = c[w]
        if len(c) > 1 and float(c.iloc[0]) > 0:
            return float((c.iloc[-1] / c.iloc[0] - 1.0) * 100.0)
    except Exception as e:
        log.debug("benchmark hatasi: %s", e)
    return float("nan")


def backtest_symbol(cfg: BTConfig, ticker: str, idx_daily_close):
    """Doner: (tier->trades, tier->sig_fwd_list, all_fwd_list)."""
    empty = ({t: [] for t in cfg.tiers}, {t: [] for t in cfg.tiers}, [])
    try:
        df = fetch_bt(cfg, ticker)
        min_bars = cfg.htf_len + cfg.max_bars + 10
        if df is None or len(df) < min_bars:
            return empty
        score, gate_ok, atr_v = compute_signals(df, idx_daily_close, cfg)
        score_np = score.to_numpy(); gate_np = gate_ok.to_numpy()
        fwd = _fwd_returns(df, cfg)
        finite = np.isfinite(fwd)
        # out-of-sample: gostergeler TUM gecmiste hesaplanir (tam isinma),
        # ama yalnizca pencere icindeki girisleri sayariz.
        win = _window_mask(df.index, cfg.start, cfg.end)
        all_fwd = fwd[win & finite].tolist()

        tier_trades = {}; tier_sigfwd = {}
        for t in cfg.tiers:
            mask = (score_np == t) & gate_np & win
            tier_trades[t] = simulate_trades(ticker, df, mask, atr_v, cfg, t)
            tier_sigfwd[t] = fwd[mask & finite].tolist()
        return tier_trades, tier_sigfwd, all_fwd
    except Exception as e:
        log.debug("%s backtest hatasi: %s", ticker, e)
        return empty


# ============================================================
# RAPOR — katman karsilastirmasi
# ============================================================
def _tier_stats(trades: list) -> dict:
    if not trades:
        return dict(n=0, win=float("nan"), exp=float("nan"), pf=float("nan"))
    r = pd.Series([t["getiri"] for t in trades])
    n = len(r)
    wins = r[r > 0]; losses = r[r <= 0]
    pf = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")
    return dict(n=n, win=len(wins) / n * 100, exp=r.mean() * 100, pf=pf)


def _print_holding(trades: list, interval: str):
    """Ortalama tutus suresi (bar) + cikis nedeni dagilimi. Kazanan/kaybeden ayri."""
    if not trades:
        return
    df = pd.DataFrame(trades)
    unit = "gün" if interval == "1d" else "4s-bar"
    w = df[df["getiri"] > 0]; lo = df[df["getiri"] <= 0]
    print(f"  {'-'*66}")
    print(f"  BEKLEME SURESI (>= min_score, ortalama, 1 bar = 1 {unit}):")
    print(f"    Tüm işlemler : {df['bar'].mean():>5.1f} bar")
    if len(w):
        print(f"    Kazananlar   : {w['bar'].mean():>5.1f} bar   ({len(w)} işlem)")
    if len(lo):
        print(f"    Kaybedenler  : {lo['bar'].mean():>5.1f} bar   ({len(lo)} işlem)")
    # cikis nedeni
    print(f"  ÇIKIŞ NEDENİ:")
    isim = {"stop": "stop (zarar-kes)", "hedef": "hedef", "zaman": "zaman aşımı"}
    for neden, g in df.groupby("neden"):
        pay = len(g) / len(df) * 100
        print(f"    {isim.get(neden, neden):<18}: {len(g):>5} adet  (%{pay:>4.1f})   "
              f"ort getiri {g['getiri'].mean()*100:>+5.1f}%   ort {g['bar'].mean():>4.1f} bar")


def report_tiers(cfg: BTConfig, tier_trades, tier_sigfwd, all_fwd, bench, out_csv):
    base_med = (np.median(np.array(all_fwd)) * 100) if all_fwd else float("nan")

    # tum islemleri tek CSV'ye yaz (skor sutunlu)
    flat = [tr for t in cfg.tiers for tr in tier_trades[t]]
    if flat:
        pd.DataFrame(flat).to_csv(out_csv, index=False, encoding="utf-8-sig")

    L = "=" * 70
    mod_ad = "A-MODU (trend takibi)" if cfg.mode == "A" else "B-MODU (dip donus)"
    pencere = ""
    if cfg.start or cfg.end:
        pencere = f", {cfg.start or 'basi'} -> {cfg.end or 'sonu'}"
    if cfg.mode == "B" and not cfg.use_candle:
        pencere += ", formasyonsuz"
    print(f"\n{L}\n  BIST {mod_ad} — SKOR KATMANI BACKTEST  ({cfg.interval}{pencere})\n{L}")
    print(f"  Baseline (tum barlar) medyan ileri getiri : {base_med:+.2f}%")
    print(f"  {'-'*66}")
    print(f"  {'Skor':<6}{'Islem':>8}{'Kazanma':>10}{'Beklenti':>11}{'PF':>7}{'Giris-edge':>13}")
    print(f"  {'-'*66}")

    edges = {}
    for t in cfg.tiers:
        st = _tier_stats(tier_trades[t])
        sf = np.array(tier_sigfwd[t])
        sig_med = (np.median(sf) * 100) if len(sf) else float("nan")
        edge = (sig_med - base_med) if np.isfinite(sig_med) and np.isfinite(base_med) else float("nan")
        edges[t] = edge
        if st["n"] == 0:
            print(f"  {t:<6}{0:>8}{'-':>10}{'-':>11}{'-':>7}{'-':>13}")
            continue
        flag = "" if not np.isfinite(edge) else ("  EDGE" if edge > 0 else "")
        small = "  (az ornek)" if st["n"] < 30 else ""
        print(f"  {t:<6}{st['n']:>8}{st['win']:>9.1f}%{st['exp']:>+10.2f}%{st['pf']:>7.2f}"
              f"{edge:>+12.2f}%{flag}{small}")

    # birlesik (>= min_score) referans satiri
    comb = [tr for t in cfg.tiers for tr in tier_trades[t]]
    cs = _tier_stats(comb)
    comb_sf = np.concatenate([np.array(tier_sigfwd[t]) for t in cfg.tiers]) if comb else np.array([])
    comb_med = (np.median(comb_sf) * 100) if len(comb_sf) else float("nan")
    comb_edge = (comb_med - base_med) if np.isfinite(comb_med) and np.isfinite(base_med) else float("nan")
    print(f"  {'-'*66}")
    if cs["n"]:
        print(f"  {'>='+str(cfg.min_score):<6}{cs['n']:>8}{cs['win']:>9.1f}%{cs['exp']:>+10.2f}%"
              f"{cs['pf']:>7.2f}{comb_edge:>+12.2f}%")
    print(L)
    bench_str = f"{bench:+.1f}%" if np.isfinite(bench) else "N/A"
    print(f"  Kiyas: XU100 al-tut (donem) : {bench_str}")
    _print_holding(comb, cfg.interval)
    print(f"  {'-'*66}")

    # otomatik okuma: edge skorla artiyor mu?
    valid = [(t, edges[t]) for t in cfg.tiers if np.isfinite(edges[t])]
    if len(valid) >= 2:
        artis = all(valid[i][1] <= valid[i + 1][1] for i in range(len(valid) - 1))
        en_yuksek = valid[-1]
        if artis and en_yuksek[1] > 0:
            print("  OKUMA: Giris-edge skorla ARTIYOR ve en yuksek katman pozitif")
            print("         -> skorlama anlam tasiyor olabilir (yuksek skor = daha iyi giris).")
        elif any(e > 0 for _, e in valid):
            print("  OKUMA: Bazi katmanlarda edge pozitif ama tutarli bir artis YOK")
            print("         -> muhtemelen gurultu, guvenilir bir sinyal degil.")
        else:
            print("  OKUMA: Hicbir katmanda giris-edge'i yok (hepsi <= 0)")
            print("         -> skor ne olursa olsun giris kurali edge tasimiyor.")
    print(f"  {'-'*66}")
    print("  DURUSTLUK: Yuksek skor katmanlarinda islem AZ -> gurultu. Survivorship")
    print("  bias var (delist yok) -> iyimser. Yatirim tavsiyesi degildir.")
    print(L)
    print(f"  Tum islemler CSV: {out_csv}\n")


# ============================================================
# ORKESTRA
# ============================================================
def run(cfg: BTConfig, tickers_path: str, out_csv: str):
    tickers = s.load_universe(tickers_path)
    if cfg.limit:
        tickers = tickers[: cfg.limit]
    log.info("%d hisse backtest ediliyor (%s, mod=%s, katmanlar=%s)...",
             len(tickers), cfg.interval, cfg.mode, cfg.tiers)
    log.info("Gunluk endeks verisi cekiliyor (%s)...", cfg.index_symbol)
    idx_daily_close = fetch_index_daily(cfg)
    if idx_daily_close is None:
        log.warning("Gunluk endeks alinamadi; rolatif guc + rejim kapisi devre disi (rejim bloklamaz).")
    bench = benchmark_return(cfg)

    agg_trades = {t: [] for t in cfg.tiers}
    agg_sigfwd = {t: [] for t in cfg.tiers}
    agg_allfwd = []
    done = 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = {ex.submit(backtest_symbol, cfg, t, idx_daily_close): t for t in tickers}
        for f in as_completed(futs):
            done += 1
            if done % 50 == 0 or done == len(tickers):
                log.info("Ilerleme: %d/%d", done, len(tickers))
            tt, ts, af = f.result()
            for k in cfg.tiers:
                agg_trades[k] += tt[k]
                agg_sigfwd[k] += ts[k]
            agg_allfwd += af
    report_tiers(cfg, agg_trades, agg_sigfwd, agg_allfwd, bench, out_csv)


def parse_args():
    p = argparse.ArgumentParser(description="BIST Backtest — skor katmani (A / B modu)")
    p.add_argument("--interval", choices=["4h", "1d"], default="4h")
    p.add_argument("--min-score", type=int, default=3, help="gosterilecek en dusuk katman (katmanlar: bu..5)")
    p.add_argument("--mode", choices=["A", "B", "AB"], default="B",
                   help="B = dip donus (varsayilan), A = trend takibi")
    p.add_argument("--start", default="", help="out-of-sample: bu tarihten SONRAKI girisler (YYYY-MM-DD)")
    p.add_argument("--end", default="", help="out-of-sample: bu tarihten ONCEKI girisler (YYYY-MM-DD)")
    p.add_argument("--no-candle", action="store_true", help="B-modu: mum formasyonu kosulunu kaldir (donus=sadece kirilim)")
    p.add_argument("--sr", action="store_true",
                   help="Destek/direnc filtresi: B = destege <=%%2 yakin, A = dirence >=%%3 alan")
    p.add_argument("--tickers", default="tickers.txt")
    p.add_argument("--stop-atr", type=float, default=2.0)
    p.add_argument("--stop-pct", type=float, default=0.0,
                   help="SABIT yuzde stop, orn 3 = entry'nin %%3 altinda. 0 = ATR stop kullan.")
    p.add_argument("--target-atr", type=float, default=3.0)
    p.add_argument("--max-bars", type=int, default=20)
    p.add_argument("--cost", type=float, default=0.004, help="gidis-donus maliyet (0.004 = %%0.4)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    cfg = BTConfig(interval=args.interval, min_score=args.min_score, mode=args.mode,
                   start=args.start, end=args.end, use_candle=not args.no_candle,
                   use_sr=args.sr,
                   stop_atr=args.stop_atr, stop_pct=args.stop_pct, target_atr=args.target_atr,
                   max_bars=args.max_bars, cost_roundtrip=args.cost,
                   workers=args.workers, limit=args.limit, use_cache=not args.no_cache)
    if cfg.stop_pct > 0:
        logging.info("STOP MODU: sabit %%%.1f (entry x %.4f)  |  hedef: %.1fxATR",
                     cfg.stop_pct, 1 - cfg.stop_pct / 100.0, cfg.target_atr)
    else:
        logging.info("STOP MODU: %.1fxATR  |  hedef: %.1fxATR", cfg.stop_atr, cfg.target_atr)
    out = args.out or f"bist_{args.mode.lower()}_katman_{datetime.now():%Y%m%d_%H%M}.csv"
    run(cfg, args.tickers, out)


if __name__ == "__main__":
    main()