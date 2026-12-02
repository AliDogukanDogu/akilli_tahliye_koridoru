import os
import sqlite3

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

KLASOR = os.path.dirname(os.path.abspath(__file__))
DB_YOLU = os.path.join(KLASOR, "..", "kavsak_durum.db")  # siren_test.py'nin yazdığı dosya
WEB = os.path.join(KLASOR, "..", "docs")  # harita dosyaları (GitHub Pages de buradan yayınlar)

app = FastAPI()


@app.get("/api/durumlar")
def get_durumlar():
    """Her sensörün satırı: {"1": {"aktif": true, "konum_yonu": "...", "ses_siddeti": ..., ...}, ...}"""
    try:
        conn = sqlite3.connect(DB_YOLU, timeout=5)
        conn.row_factory = sqlite3.Row
        satirlar = [dict(r) for r in conn.execute("SELECT * FROM kavsaklar")]
        conn.close()
    except sqlite3.Error:
        # Veritabanı ya da tablo henüz yoksa (siren_test.py çalışmamış) hepsi normal görünür
        satirlar = []
    return {str(r["sensor_id"]): {**r, "aktif": bool(r["tahliye_aktif"])} for r in satirlar}


# En sona: /api dışındaki her istek docs/ klasöründen sunulur (index.html, *.geojson)
app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
