#!/usr/bin/env python3
"""
Tedbir / VBTS Listesi Guncelleyici
==================================
Gozetimdeki (VBTS / tedbirli) hisseleri 'exclusions.txt'ye yazar.
Tarayici bu dosyadaki hisseleri otomatik ELER (zaten destekliyor).

KULLANIM
--------
1) GUVENILIR YOL (kopyala-yapistir):
   Broker uygulamandan / KAP'tan tedbirli hisse listesini kopyala,
   bir dosyaya yapistir (or. tedbir.txt), sonra:
       python3 tedbir_guncelle.py --dosya tedbir.txt
   Metin karisik olabilir (tarih, aciklama vs.) — script sadece
   tickers.txt'de GERCEKTEN var olan kodlari ayiklar, gerisini atar.

2) DENEYSEL (otomatik KAP):
       python3 tedbir_guncelle.py --kap
   Calismazsa (KAP yapisi degisir), 1. yola don.

NOT: Eklemeli calisir — eski exclusions.txt'yi silmez, uzerine ekler.
Listeyi temizlemek istersen:  python3 tedbir_guncelle.py --sifirla
"""
from __future__ import annotations

import argparse
import os
import re
import sys

TICKER_RE = re.compile(r"\b[A-Z]{3,6}\b")


def load_universe(path: str) -> set:
    """tickers.txt'deki gecerli kodlar — yanlis pozitifleri elemek icin."""
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0]
            for tok in re.split(r"[,;\s]+", line):
                tok = tok.strip().upper().replace(".IS", "")
                if re.fullmatch(r"[A-Z0-9]{1,12}", tok):
                    out.add(tok)
    return out


def extract_tickers(text: str, universe: set) -> set:
    """Metinden hisse kodlarini ayikla; universe doluysa sadece gecerli olanlari tut."""
    found = set(TICKER_RE.findall(text.upper()))
    if universe:
        found &= universe          # sadece gercekten var olan hisseler
    return found


def read_existing(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {l.strip().upper() for l in f if l.strip() and not l.startswith("#")}


def write_exclusions(path: str, tickers: set):
    tickers = sorted(tickers)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Tedbir/VBTS — taranmayacak hisseler (tedbir_guncelle.py uretir)\n")
        for t in tickers:
            f.write(t + "\n")


def fetch_kap_experimental() -> str:
    """DENEYSEL: KAP'tan VBTS metnini cekmeyi dener. Basarisizsa bos doner."""
    try:
        import urllib.request
        import json
        url = "https://www.kap.org.tr/tr/api/memberDisclosureQuery"
        body = json.dumps({
            "fromDate": "", "toDate": "", "year": "", "prd": "",
            "term": "", "ruleType": "", "bdkReview": "",
            "disclosureClass": "", "index": "", "market": "",
            "isLate": "", "subjectList": ["4028328c594bfdca01594c0af9aa0057"],  # VBTS konu kodu (degisebilir)
            "mkkMemberOidList": [], "memberType": "IGS", "fromSrc": "N",
            "srcCategory": "", "discIndex": [],
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8", "ignore")
    except Exception as e:
        print(f"[!] KAP otomatik cekme basarisiz: {e}")
        return ""


def main():
    p = argparse.ArgumentParser(description="Tedbir/VBTS listesi -> exclusions.txt")
    p.add_argument("--dosya", help="Yapistirdigin tedbir listesi dosyasi (her tur metin olur)")
    p.add_argument("--kap", action="store_true", help="DENEYSEL: KAP'tan otomatik cek")
    p.add_argument("--tickers", default="tickers.txt")
    p.add_argument("--out", default="exclusions.txt")
    p.add_argument("--sifirla", action="store_true", help="exclusions.txt'yi bosalt")
    args = p.parse_args()

    if args.sifirla:
        write_exclusions(args.out, set())
        print(f"[+] {args.out} sifirlandi.")
        return

    universe = load_universe(args.tickers)
    if not universe:
        print(f"[!] {args.tickers} bulunamadi/bos. Kodlar dogrulanamayacak (yine de devam).")

    text = ""
    if args.dosya:
        if not os.path.exists(args.dosya):
            print(f"[!] Dosya yok: {args.dosya}")
            sys.exit(1)
        with open(args.dosya, encoding="utf-8") as f:
            text = f.read()
    elif args.kap:
        print("[*] KAP'tan deneniyor (deneysel)...")
        text = fetch_kap_experimental()
        if not text:
            print("[!] Cekilemedi. Listeyi elle kopyalayip --dosya ile ver:")
            print("    python3 tedbir_guncelle.py --dosya tedbir.txt")
            sys.exit(1)
    else:
        print("Kullanim: --dosya tedbir.txt   ya da   --kap   (detay: -h)")
        sys.exit(1)

    yeni = extract_tickers(text, universe)
    if not yeni:
        print("[!] Metinde gecerli hisse kodu bulunamadi. Dogru listeyi yapistirdin mi?")
        sys.exit(1)

    eski = read_existing(args.out)
    toplam = eski | yeni
    write_exclusions(args.out, toplam)
    eklenen = sorted(yeni - eski)
    print(f"[+] {len(yeni)} tedbirli hisse bulundu, {len(eklenen)} yeni eklendi.")
    print(f"[+] Toplam {len(toplam)} hisse {args.out} icinde, taramada elenecek.")
    if eklenen:
        print("    Yeni:", ", ".join(eklenen))


if __name__ == "__main__":
    main()
