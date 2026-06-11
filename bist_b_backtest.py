#!/usr/bin/env python3
"""
BIST B-Modu Backtest
====================
Tarayicidaki AYNI B kurallarini gecmis veride test eder ve gercekten edge var mi olcer.

Giris : skor >= esik & kapilar (ADX / likidite / yapi)  -- tarayici ile ayni.
Cikis : ATR stop  /  ATR hedef  /  zaman stopu (max bar).

== DURUSTLUK NOTLARI (her calismada okunmali) ==
- Look-ahead YOK: sinyal bar t'de uretilir, giris t+1 ACILISINDA yapilir.
- Ayni barda hem stop hem hedef tetiklenirse KOTUMSER (stop) varsayilir.
- Maliyet: her islemde gidis-donus komisyon+kayma dusulur (varsayilan %0.4).
- SURVIVORSHIP BIAS: yfinance sadece bugun listede olan hisseleri verir; delist olanlar
  yok. Bu, sonuclari gercekte olduğundan IYIMSER gosterir. (Ucretsiz veriyle kacinilmaz.)
- 4h ornek ~2 yil ile sinirli (yfinance 1h limiti) -> orneklem kucuk olabilir.
- Es-zamanli pozisyonlar basitlestirildi: hisse basina ayni anda tek islem.
- Yapi kapisi burada 4h icin uzun EMA (proxy); tarayicidaki gunluk EMA200'un yaklasigi.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

import bist_b_screener as s  # ayni indikator matematigi + resample

log = logging.getLogger("backtest")


@dataclass
class BTConfig:
    interval: str = "4h"
    min_score: int = 3
    # tarayici parametreleri (ayni)
    rsi_len: int = 14
    bb_len: int = 20
    bb_mult: float = 2.0
    vol_len: int = 20
    vol_mult: float = 1.3
    adx_len: int = 14
    adx_strong: float = 30.0
    rs_lookback: int = 10
    min_turnover_tl: float = 5_000_000.0
    htf_factor: float = 0.90
    # cikis kurallari
    stop_atr: float = 2.0
    target_atr: float = 3.0
    max_bars: int = 20
    atr_len: int = 14
    cost_roundtrip: float = 0.004
    # veri kalitesi / saglamlik
    min_price: float = 1.0          # bu fiyatin altini ele (kurus hisse / bozuk veri)
    max_atr_ratio: float = 0.35     # ATR/fiyat bunu asarsa setup bozuk -> ele
    # veri
    index_symbol: str = "XU100.IS"
    workers: int = 3
    limit: int = 0
    use_cache: bool = True
    cache_dir: str = ".cache_bist_bt"

    @property
    def htf_len(self) -> int:
        return 400 if self.interval == "4h" else 200

    @property
    def fetch_interval(self) -> str:
        return "1h" if self.interval == "4h" else "1d"

    @property
    def fetch_period(self) -> str:
        return "729d" if self.interval == "4h" else "5y"


# ============================================================
# SINYAL (vektorel — her bar icin skor, tarayici mantigiyla ayni)
# ============================================================
def compute_signals(df: pd.DataFrame, idx_close, cfg: BTConfig):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    rsi_v = s.rsi(c, cfg.rsi_len)
    _, _, bb_low = s.bollinger(c, cfg.bb_len, cfg.bb_mult)
    _, _, hist = s.macd(c)
    plus_di, minus_di, adx_v = s.dmi_adx(h, l, c, cfg.adx_len)
    vol_avg = s.sma(v, cfg.vol_len)
    vwap_v = s.session_vwap(df)
    atr_v = s.atr(h, l, c, cfg.atr_len)
    bull = s.candle_patterns(df)
    ema_htf = s.ema(c, cfg.htf_len)

    rsi_cond = (rsi_v.rolling(5).min() < 30) & (rsi_v > rsi_v.shift(1))
    bb_cond = ((l - bb_low).rolling(5).min() <= 0) & (c > bb_low)
    oversold = (rsi_cond | bb_cond).fillna(False)
    macd_turn = ((hist > hist.shift(1)) & (hist.shift(1) <= hist.shift(2))).fillna(False)
    reversal = (bull & macd_turn).fillna(False)
    vol_dim = (v > vol_avg * cfg.vol_mult).fillna(False)
    vwap_dim = ((c <= vwap_v) & (c > c.shift(1))).fillna(False)

    if idx_close is not None:
        idx_c = idx_close.reindex(c.index).ffill()
        ratio = c / idx_c.replace(0.0, np.nan)
        rs_dim = (ratio > ratio.shift(cfg.rs_lookback)).fillna(False)
    else:
        rs_dim = pd.Series(False, index=c.index)

    score = (oversold.astype(int) + reversal.astype(int) + vol_dim.astype(int)
             + vwap_dim.astype(int) + rs_dim.astype(int))

    strong_down = ((adx_v > cfg.adx_strong) & (minus_di > plus_di)).fillna(False)
    adx_gate = ~strong_down
    liq_ok = (s.sma(c * v, cfg.vol_len) >= cfg.min_turnover_tl).fillna(False)
    structure_ok = (c > ema_htf * cfg.htf_factor).fillna(False)

    signal = ((score >= cfg.min_score) & adx_gate & liq_ok & structure_ok).fillna(False)
    return signal, atr_v


# ============================================================
# ISLEM SIMULASYONU (giris t+1 acilis; stop/hedef/zaman cikisi)
# ============================================================
def simulate_trades(ticker: str, df: pd.DataFrame, signal: pd.Series, atr_v: pd.Series, cfg: BTConfig):
    o = df["Open"].to_numpy(); h = df["High"].to_numpy()
    l = df["Low"].to_numpy(); c = df["Close"].to_numpy()
    atr = atr_v.to_numpy(); times = df.index
    n = len(c)
    sig_pos = np.where(signal.to_numpy())[0]
    trades = []
    cooldown = -1  # acik islem bitene kadar yeni giris yok

    for pt in sig_pos:
        if pt <= cooldown:
            continue
        ep = pt + 1  # giris bari (t+1)
        if ep >= n:
            continue
        a = atr[pt]; entry = o[ep]
        if not (np.isfinite(a) and np.isfinite(entry)) or a <= 0 or entry <= 0:
            continue
        if entry < cfg.min_price:                  # kurus hisse / bozuk veri ele
            continue
        if a / entry > cfg.max_atr_ratio:           # patolojik oynaklik -> stop -100%'u asabilir, ele
            continue
        stop = entry - cfg.stop_atr * a
        if stop <= 0:
            continue
        target = entry + cfg.target_atr * a
        end = min(ep + cfg.max_bars, n - 1)
        exit_price = None; reason = None; xpos = None
        j = ep
        while j <= end:
            if l[j] <= stop:                  # once stop (kotumser)
                exit_price = stop; reason = "stop"; xpos = j; break
            if h[j] >= target:
                exit_price = target; reason = "hedef"; xpos = j; break
            j += 1
        if exit_price is None:
            xpos = end; exit_price = c[end]; reason = "zaman"
        net = (exit_price / entry - 1.0) - cfg.cost_roundtrip
        net = max(net, -1.0)                         # bir islem en fazla %100 kaybeder
        trades.append(dict(
            ticker=ticker.replace(".IS", ""), giris_t=str(times[ep]), cikis_t=str(times[xpos]),
            giris=round(float(entry), 4), cikis=round(float(exit_price), 4),
            neden=reason, bar=int(xpos - ep + 1), getiri=float(net),
        ))
        cooldown = xpos
    return trades


# ============================================================
# VERI
# ============================================================
def fetch_bt(cfg: BTConfig, ticker: str, retries: int = 2):
    if cfg.use_cache:
        cp = os.path.join(cfg.cache_dir,
                          f"{ticker.replace('.', '_')}_{cfg.interval}_{datetime.now():%Y%m%d}.parquet")
        if os.path.exists(cp):
            try:
                return pd.read_parquet(cp)
            except Exception:
                pass
    import yfinance as yf
    for a in range(retries + 1):
        try:
            df = yf.download(ticker, period=cfg.fetch_period, interval=cfg.fetch_interval,
                             auto_adjust=True, progress=False, threads=False)
            if df is None or df.empty:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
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


def backtest_symbol(cfg: BTConfig, ticker: str, idx_close):
    df = fetch_bt(cfg, ticker)
    min_bars = cfg.htf_len + cfg.max_bars + 10
    if df is None or len(df) < min_bars:
        return [], [], []
    signal, atr_v = compute_signals(df, idx_close, cfg)
    trades = simulate_trades(ticker, df, signal, atr_v, cfg)
    # GIRIS KALITESI olcumu: ham ileri getiri (stop/hedef YOK) -> sadece giris iyi mi?
    #   her bardan t+1 acilis -> max_bars sonra kapanis, net. Sinyal barlari vs TUM barlar.
    o = df["Open"].to_numpy(); c = df["Close"].to_numpy(); n = len(c)
    cost = cfg.cost_roundtrip; mb = cfg.max_bars
    sig_mask = signal.to_numpy()
    sig_fwd = []; all_fwd = []
    for i in range(n - 1):
        e = o[i + 1]; x = c[min(i + 1 + mb, n - 1)]
        if e > 0 and np.isfinite(e) and np.isfinite(x):
            ret = x / e - 1.0 - cost
            if -0.99 < ret < 10.0:  # bozuk/uc fiyat suzgeci (kurus hisseleri vb.)
                all_fwd.append(ret)
                if sig_mask[i]:
                    sig_fwd.append(ret)
    return trades, sig_fwd, all_fwd


# ============================================================
# RAPOR
# ============================================================
def report(cfg: BTConfig, trades, sig_fwd, all_fwd, idx_close, out_csv):
    if not trades:
        log.warning("Hic islem uretilmedi. min-score dusur ya da veri/liste kontrol et.")
        return
    df = pd.DataFrame(trades)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    r = df["getiri"]
    n = len(r)
    wins = r[r > 0]; losses = r[r <= 0]
    win_rate = len(wins) / n * 100
    avg = r.mean() * 100
    med = r.median() * 100
    aw = wins.mean() * 100 if len(wins) else 0.0
    al = losses.mean() * 100 if len(losses) else 0.0
    pf = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")
    reasons = (df["neden"].value_counts(normalize=True) * 100).round(1).to_dict()

    # GIRIS KALITESI: medyan (uc degerlere dayanikli) ham ileri getiri
    sig_arr = np.array(sig_fwd); all_arr = np.array(all_fwd)
    sig_med = np.median(sig_arr) * 100 if len(sig_arr) else float("nan")
    base_med = np.median(all_arr) * 100 if len(all_arr) else float("nan")
    sig_mean = np.mean(sig_arr) * 100 if len(sig_arr) else float("nan")
    base_mean = np.mean(all_arr) * 100 if len(all_arr) else float("nan")
    edge_med = sig_med - base_med

    # XU100 kiyas (gecerli ilk/son deger ile -> nan sorunu cozuldu)
    iv = idx_close.dropna() if idx_close is not None else None
    bench = ((iv.iloc[-1] / iv.iloc[0] - 1) * 100) if iv is not None and len(iv) > 1 else float("nan")

    L = "=" * 64
    print(f"\n{L}\n  BIST B-MODU BACKTEST SONUCU  ({cfg.interval}, min_skor={cfg.min_score})\n{L}")
    print("  [1] TUM STRATEJI (giris + stop/hedef/zaman cikisi)")
    print(f"      Islem sayisi          : {n}")
    print(f"      Kazanma orani         : {win_rate:.1f}%")
    print(f"      Ortalama getiri/islem : {avg:+.2f}%   (medyan {med:+.2f}%)")
    print(f"      Ort. kazanc / kayip   : {aw:+.2f}% / {al:+.2f}%")
    print(f"      Profit factor         : {pf:.2f}   (>1 karli, >1.5 iyi)")
    print(f"      Ort. tutma suresi     : {df['bar'].mean():.1f} bar")
    print(f"      Cikis nedenleri       : {reasons}")
    print(f"  {'-'*60}")
    print("  [2] SADECE GIRIS KALITESI (stop/hedef YOK, ham ileri getiri)")
    print(f"      -> Giris kuralinin tek basina degeri. Cikis ayarindan bagimsiz.")
    print(f"      Sinyal sonrasi (medyan): {sig_med:+.2f}%   (ort {sig_mean:+.2f}%)")
    print(f"      Rastgele bar  (medyan) : {base_med:+.2f}%   (ort {base_mean:+.2f}%)")
    flag = "GIRIS EDGE VAR" if edge_med > 0 else "GIRIS EDGE YOK"
    print(f"      -> Medyan farki (edge) : {edge_med:+.2f}%   ({flag})")
    print(f"  {'-'*60}")
    print(f"  Kiyas: XU100 al-tut (donem) : {bench:+.1f}%")
    print(L)
    print("  YORUM: [2] pozitif ama [1] zararliysa -> giris iyi, CIKIS ayari bozuk")
    print("  (stop/hedef/sure). [2] de ~0/negatifse -> giris kurali edge tasimiyor.")
    print(f"  {'-'*60}")
    print("  DURUSTLUK: Survivorship bias var (delist olanlar yok) -> sonuclar")
    print("  iyimser olabilir. Bu bir edge GOSTERGESI; gelecek garantisi degil")
    print("  ve yatirim tavsiyesi degildir.")
    print(L)
    print(f"  Tum islemler CSV: {out_csv}\n")


# ============================================================
# ORKESTRA
# ============================================================
def run(cfg: BTConfig, tickers_path: str, out_csv: str):
    tickers = s.load_universe(tickers_path)
    if cfg.limit:
        tickers = tickers[: cfg.limit]
    log.info("%d hisse backtest ediliyor (%s, min_skor=%d)...", len(tickers), cfg.interval, cfg.min_score)
    log.info("Endeks verisi cekiliyor (%s)...", cfg.index_symbol)
    idx_df = fetch_bt(cfg, cfg.index_symbol)
    idx_close = idx_df["Close"] if idx_df is not None else None
    if idx_close is None:
        log.warning("Endeks alinamadi; rolatif guc boyutu devre disi kalacak.")

    all_trades = []; sig_fwd = []; all_fwd = []; done = 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = {ex.submit(backtest_symbol, cfg, t, idx_close): t for t in tickers}
        for f in as_completed(futs):
            done += 1
            if done % 50 == 0 or done == len(tickers):
                log.info("Ilerleme: %d/%d", done, len(tickers))
            tr, sf, af = f.result()
            all_trades += tr; sig_fwd += sf; all_fwd += af
    report(cfg, all_trades, sig_fwd, all_fwd, idx_close, out_csv)


def parse_args():
    p = argparse.ArgumentParser(description="BIST B-Modu Backtest")
    p.add_argument("--interval", choices=["4h", "1d"], default="4h")
    p.add_argument("--min-score", type=int, default=3)
    p.add_argument("--tickers", default="tickers.txt")
    p.add_argument("--stop-atr", type=float, default=2.0)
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
    cfg = BTConfig(interval=args.interval, min_score=args.min_score,
                   stop_atr=args.stop_atr, target_atr=args.target_atr,
                   max_bars=args.max_bars, cost_roundtrip=args.cost,
                   workers=args.workers, limit=args.limit, use_cache=not args.no_cache)
    out = args.out or f"bist_b_backtest_{datetime.now():%Y%m%d_%H%M}.csv"
    run(cfg, args.tickers, out)


if __name__ == "__main__":
    main()
