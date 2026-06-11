# BIST B-Modu Dip Dönüş Tarayıcı

Düşmüş, aşırı satılmış ve **dönüşe geçen** BIST hisselerini tarar (ortalamaya dönüş / mean-reversion). Varsayılan zaman dilimi **4 saatlik**. Ücretsiz `yfinance` verisiyle çalışır.

## Kurulum

```bash
pip install -r requirements.txt
```

Python 3.10+ önerilir.

## Hisse listesini hazırla

`tickers.txt` dosyasına BIST sembollerini koy. En kolayı: TradingView'deki **"BIST Tümü"** izleme listeni dışa aktarıp (liste menüsü `...` → Dışa aktar) çıkan metni `tickers.txt`'ye yapıştırmak. Virgüllü `BIST:XXX` formatı ve `###` bölüm başlıkları otomatik işlenir. Dosyada şimdiden test için 15 likit hisse var.

## Çalıştır

```bash
python bist_b_screener.py --interval 4h --min-score 3
```

Faydalı seçenekler:

| Seçenek | Açıklama | Varsayılan |
|---|---|---|
| `--interval` | `4h` veya `1d` | `4h` |
| `--min-score` | Kısa listede min skor (0-5) | `3` |
| `--workers` | Paralel indirme iş parçacığı | `8` |
| `--limit N` | Sadece ilk N hisse (test için) | hepsi |
| `--tickers` | Liste dosyası yolu | `tickers.txt` |
| `--exclude` | Tedbir/hariç liste | `exclusions.txt` |
| `--out` | CSV çıktı yolu | otomatik tarihli |
| `--no-cache` | Günlük önbelleği kapat | açık |
| `--verbose` | Ayrıntılı log | kapalı |

İlk test:

```bash
python bist_b_screener.py --limit 15 --min-score 2
```

## Çıktı

- Tüm hisseler için **CSV** (skora göre sıralı): skor, her boyut, RSI, ADX, ortalama işlem hacmi vb.
- Konsola **kısa liste**: "uygun" kapılarını geçen ve skoru eşiği aşanlar.

### Skor mantığı (0-5)
Aşırı satım · dönüş tetiği (mum + MACD) · hacim · VWAP dönüşü · rölatif güç (XU100'e karşı).

### Kapılar (filtre)
ADX (güçlü düşüş trendinde = düşen bıçak değil) · likidite (min TL işlem hacmi) · günlük yapı (serbest düşüşte değil). Bunların hepsi geçilmezse `uygun = 0`.

### Yumuşak filtre
`rejim_ok`: XU100 günlük EMA50 üstündeyse piyasa risk-açık demektir.

## Ayar ipuçları
- Çok az sonuç çıkıyorsa: `--min-score 2`, ya da `Config.vol_mult` / `stretch_pct` değerlerini gevşet.
- Çok fazla çıkıyorsa: `--min-score 4`, ya da `min_turnover_tl`'yi yükselt.
- Tüm parametreler dosyanın başındaki `Config` sınıfında.

## Tedbir/VBTS filtresi
`exclusions.txt`'ye gözetimdeki/tedbirli hisseleri yaz — taranmaz. Bu veri yfinance'te yok; istersen KAP'tan scrape ile otomatikleştirilebilir (senin alanın).

## Önemli notlar — dürüstçe
- **4 saatlik mumlar saat-hizalı** (1h'tan resample). TradingView'in seans-hizalı 4h'ından milimetrik farklı olabilir; tarama için sorun değil.
- 4h mum **kapandıktan sonra** çalıştır — açık barda değerler oynar.
- **Bu bir yatırım tavsiyesi değil.** Tarayıcı fikir üretir, karar vermez. Edge'in çoğu sonraki adımlarda: grafiğe gözle bak (simetrik üçgen vb.) → tedbir/haber kontrolü → ATR ile stop ve pozisyon yönetimi.
- B modunun en büyük tehlikesi gerçek bir kötü haberle düşen hisseyi "ucuz" diye almak. Kısa listeyi mutlaka haber/KAP açısından eleştir.

## Sıradaki adım
Aynı kuralların **backtest** versiyonu — bu kuralların geçmişte gerçekten işe yarayıp yaramadığını ölçmek için. Hazır olunca yazarız.
