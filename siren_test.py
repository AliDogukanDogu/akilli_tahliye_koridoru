import os
import time
import sounddevice as sd
import librosa
import numpy as np
import joblib
import warnings
import sqlite3
import datetime

warnings.filterwarnings('ignore')

# --- SİSTEM AYARLARI ---
AKTIF_SENSOR_ID = 2      # Bu cihaz hangi sensörü temsil ediyorsa onu seç (1, 2 veya 3)
TAHLIYE_SURESI = 15      # Kavşağın boşalması için gereken bekleme süresi (saniye)

SURE = 3
ORNEKLEME_HIZI = 22050
SES_ESIGI = 0.015

# Dosya yollarını dinamik hale getir
KLASOR = os.path.dirname(os.path.abspath(__file__))
DB_YOLU = os.path.join(KLASOR, 'kavsak_durum.db')
MODEL_YOLU = os.path.join(KLASOR, 'makine_öğrenmesi', 'akilli_tahliye_modeli.pkl')

# 1. Veritabanını ve 3 sensör kaydını hazırlayan fonksiyon
def veritabani_kur():
    conn = sqlite3.connect(DB_YOLU, timeout=10)
    cursor = conn.cursor()
    
    # Tablo şemasını 3 sensör ve boolean (1/0) yapısına göre oluştur
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS kavsaklar (
            sensor_id INTEGER PRIMARY KEY,
            konum_yonu TEXT,
            tahliye_aktif INTEGER,
            son_guncelleme DATETIME
        )
    ''')

    # Haritadaki canlı veri paneli için tespit ayrıntıları (eski veritabanlarına da eklenir)
    for sutun, tip in [('ses_siddeti', 'REAL'), ('baskin_frekans', 'REAL'),
                       ('tahmin', 'TEXT'), ('kalan_sure', 'INTEGER'), ('aciklama', 'TEXT')]:
        try:
            cursor.execute(f'ALTER TABLE kavsaklar ADD COLUMN {sutun} {tip}')
        except sqlite3.OperationalError:
            pass  # sütun zaten var

    # 3 sensör için başlangıç kayıtlarını ekle (0 = False, 1 = True)
    baslangic_sensorleri = [
        (1, 'Kuzey Girişi', 0),
        (2, 'Doğu Girişi', 0),
        (3, 'Batı Girişi', 0)
    ]
    
    for s_id, yon, durum in baslangic_sensorleri:
        cursor.execute('''
            INSERT OR IGNORE INTO kavsaklar (sensor_id, konum_yonu, tahliye_aktif, son_guncelleme) 
            VALUES (?, ?, ?, datetime('now', 'localtime'))
        ''', (s_id, yon, durum))
        
    conn.commit()
    conn.close()

# 2. İlgili sensörün tahliye durumunu güncelleyen fonksiyon
def durumu_guncelle(sensor_id, aktif_mi, ses_siddeti=None, baskin_frekans=None,
                    tahmin=None, kalan_sure=0, aciklama=None):
    conn = sqlite3.connect(DB_YOLU, timeout=10)
    cursor = conn.cursor()
    zaman = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    deger = 1 if aktif_mi else 0  # SQLite'da True = 1, False = 0 olarak tutulur

    cursor.execute('''
        UPDATE kavsaklar
        SET tahliye_aktif = ?, son_guncelleme = ?, ses_siddeti = ?, baskin_frekans = ?,
            tahmin = ?, kalan_sure = ?, aciklama = ?
        WHERE sensor_id = ?
    ''', (deger, zaman, ses_siddeti, baskin_frekans, tahmin, kalan_sure, aciklama, sensor_id))
    
    conn.commit()
    conn.close()

# Modeli Yükle ve Veritabanını Başlat
model = joblib.load(MODEL_YOLU)
veritabani_kur()

# Tahliye süresini takip etmek için zaman sayacı
tahliye_bitis_zamani = 0

print("-" * 60)
print(f"🎤 SİSTEM AKTİF (Sensör ID: {AKTIF_SENSOR_ID}) | Tahliye Tutma Süresi: {TAHLIYE_SURESI} sn")
print("-" * 60)

try:
    while True:
        ses_verisi = sd.rec(int(SURE * ORNEKLEME_HIZI), samplerate=ORNEKLEME_HIZI, channels=1, dtype='float32')
        sd.wait()
        ses_verisi = np.squeeze(ses_verisi)
        
        siren_algilandi = False
        ses_siddeti = float(np.max(np.abs(ses_verisi)))
        baskin_frekans = None
        tahmin = None

        # 1. SES ŞİDDETİ VE FREKANS KONTROLÜ
        if ses_siddeti >= SES_ESIGI:
            frekanslar = np.fft.rfftfreq(len(ses_verisi), d=1/ORNEKLEME_HIZI)
            fft_degerleri = np.abs(np.fft.rfft(ses_verisi))
            baskin_frekans = float(frekanslar[np.argmax(fft_degerleri)])

            if baskin_frekans >= 400:
                # 2. MFCC ve Yapay Zeka Tahmini
                mfccs = librosa.feature.mfcc(y=ses_verisi, sr=ORNEKLEME_HIZI, n_mfcc=40)
                mfccs_ortalama = np.mean(mfccs.T, axis=0)
                ozellikler = np.array([mfccs_ortalama])
                tahmin = str(model.predict(ozellikler)[0])

                if tahmin == 'siren' or tahmin == 'drilling':
                    siren_algilandi = True

        # Bu ölçümün kararı neden verdi? (haritadaki panelde gösterilir)
        if ses_siddeti < SES_ESIGI:
            neden = f"Ses eşiğin altında ({ses_siddeti:.3f} < {SES_ESIGI})"
        elif baskin_frekans < 400:
            neden = f"Baskın frekans düşük ({baskin_frekans:.0f} Hz < 400 Hz)"
        elif siren_algilandi:
            neden = f"Model '{tahmin}' dedi → siren"
        else:
            neden = f"Model '{tahmin}' dedi → siren değil"

        # 3. ZAMANLAYICI VE VERİTABANI GÜNCELLEME MANTIĞI
        su_an = time.time()
        olcum = dict(ses_siddeti=ses_siddeti, baskin_frekans=baskin_frekans, tahmin=tahmin)

        if siren_algilandi:
            # Siren duyulduğu an bitiş süresini şu andan itibaren +15 saniye ileri at
            tahliye_bitis_zamani = su_an + TAHLIYE_SURESI
            print(f"🚨 [Sensör {AKTIF_SENSOR_ID} - SİREN TESPİT EDİLDİ] -> Tahliye: TRUE ({TAHLIYE_SURESI} sn aktif)")
            durumu_guncelle(AKTIF_SENSOR_ID, True, kalan_sure=TAHLIYE_SURESI,
                            aciklama=f"Siren tespit edildi: {neden}", **olcum)

        elif su_an < tahliye_bitis_zamani:
            # Siren kesilmiş olsa bile 15 saniyelik süre henüz dolmadıysa TRUE kalmaya devam et
            kalan = int(tahliye_bitis_zamani - su_an)
            print(f"⏳ [Sensör {AKTIF_SENSOR_ID} - TAHLİYE DEVAM EDİYOR] -> Tahliye: TRUE (Kalan: {kalan} sn)")
            durumu_guncelle(AKTIF_SENSOR_ID, True, kalan_sure=kalan,
                            aciklama=f"Siren kesildi, koridor {kalan} sn daha açık ({neden})", **olcum)

        else:
            # Süre dolduysa ve yeni siren yoksa FALSE'a çek
            print(f"🟢 [Sensör {AKTIF_SENSOR_ID} - NORMAL AKIŞ] -> Tahliye: FALSE")
            durumu_guncelle(AKTIF_SENSOR_ID, False, kalan_sure=0,
                            aciklama=f"Normal akış: {neden}", **olcum)

except KeyboardInterrupt:
    print("\nSistem manuel olarak durduruldu.")