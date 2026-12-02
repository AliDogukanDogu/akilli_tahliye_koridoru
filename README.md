# 🚑 Akıllı Tahliye Koridoru

Kavşaklara yerleştirilen mikrofonlar ambulans, itfaiye ve polis sirenlerini yapay zeka ile tanır;
siren duyulan girişte tahliye koridoru açılır ve şehir haritasında o sensör kırmızı yanıp söner.

**Canlı demo:** https://alidogukandogu.github.io/akilli_tahliye_koridoru/ (örnek veriyle çalışan demo modu) ·
[www.alidogukandogu.com](https://www.alidogukandogu.com)

![Harita ve canlı veri paneli](docs/ekran_goruntusu.jpg)

## Nasıl çalışıyor?

`siren_test.py` mikrofonu 3 saniyelik parçalar halinde dinler ve her parça için sırayla şunlara bakar:

1. **Ses şiddeti** ≥ 0.015 mi? (sessizlik elenir)
2. **Baskın frekans** ≥ 400 Hz mi? (FFT ile; motor uğultusu gibi kalın sesler elenir)
3. **Yapay zeka modeli** sesi `siren` olarak mı sınıflandırdı? (40 MFCC özelliği + Random Forest, UrbanSound8K ile eğitildi)

Üçü de evetse o sensörün girişinde tahliye başlar. Siren kesilse de koridor **15 saniye** daha açık kalır.
Her ölçümün sonucu ve kararın nedeni `kavsak_durum.db` (SQLite) dosyasına yazılır; harita bu dosyayı okur.

```
Mikrofon ──► siren_test.py ──► kavsak_durum.db ──► akilli_sehir/main.py (FastAPI) ──► docs/index.html (harita)
```

## Klasörler

```text
akilli_tahliye_koridoru/
├── siren_test.py            # ANA ÇALIŞTIRICI: mikrofonu dinler, veritabanını günceller
├── akilli_sehir/main.py     # Haritayı ve /api/durumlar uç noktasını sunan FastAPI sunucusu
├── docs/                    # Harita arayüzü (GitHub Pages de buradan yayınlanır)
│   ├── index.html           # Leaflet haritası + canlı veri paneli
│   └── *.geojson            # Binalar, yollar, 3 sensörün konumu
├── makine_öğrenmesi/
│   ├── akilli_tahliye_modeli.pkl  # Eğitilmiş model
│   └── siren_egitim.py            # Modeli eğiten betik
├── frekans_ayırma/          # Siren seslerinin FFT analizi ve grafikleri
└── requirements.txt
```

## Kurulum

```text
git clone https://github.com/AliDogukanDogu/akilli_tahliye_koridoru.git
cd akilli_tahliye_koridoru
pip install -r requirements.txt
```

## Çalıştırma

İki terminal açın:

```text
python siren_test.py
```

```text
cd akilli_sehir
python -m uvicorn main:app
```

Tarayıcıda http://127.0.0.1:8000 adresini açın. Telefondan bir siren sesi çalın: terminalde
`🚨 [SİREN TESPİT EDİLDİ]` yazar, haritada sensör kırmızı yanıp söner ve sağdaki panel kararın nedenini gösterir.

- `siren_test.py` içindeki `AKTIF_SENSOR_ID` (1, 2 veya 3) bu bilgisayarın hangi kavşak girişini temsil ettiğini belirler.
- Harita ile `siren_test.py` aynı bilgisayarda çalışmalıdır (aynı `kavsak_durum.db` dosyasını kullanırlar).
- Sunucu olmadan açılırsa (ör. GitHub Pages) harita **demo modunda** örnek veriyle çalışır.

## Veritabanı

`kavsak_durum.db` ilk çalıştırmada otomatik oluşur. `kavsaklar` tablosu:

| Sütun | Açıklama |
| --- | --- |
| `sensor_id` | 1 Kuzey, 2 Doğu, 3 Batı girişi |
| `konum_yonu` | Girişin adı |
| `tahliye_aktif` | 1 = tahliye, 0 = normal akış |
| `son_guncelleme` | Son ölçüm zamanı |
| `ses_siddeti`, `baskin_frekans`, `tahmin` | Son ölçümün değerleri |
| `kalan_sure` | Tahliyenin bitmesine kalan saniye |
| `aciklama` | Kararın nedeni (ör. "Baskın frekans düşük (210 Hz < 400 Hz)") |

`GET /api/durumlar` bu tabloyu `{"1": {...}, "2": {...}, "3": {...}}` biçiminde döndürür.

## Modeli yeniden eğitmek

[UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) veri setini proje ana klasörüne
`urbanSound8K/` adıyla açıp `python makine_öğrenmesi/siren_egitim.py` çalıştırın.
Not: model `drilling` (matkap) sınıfını da siren sayar; iki ses frekans yapısı olarak birbirine yakın olduğu için
model bunları karıştırabiliyor ve sistem kaçırmak yerine tahliyeyi tercih ediyor.

## Proje

Tasarım ve Uygulama Projesi dersi kapsamında geliştirildi.
