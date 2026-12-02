import os
import sys
import pandas as pd
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Dosya Yollarının Ayarlanması
# UrbanSound8K veri setini proje ana klasörüne 'urbanSound8K' adıyla açın (GitHub'a yüklenmez)
KLASOR = os.path.dirname(os.path.abspath(__file__))
VERI_KLASORU = os.path.join(KLASOR, '..', 'urbanSound8K')
csv_path = os.path.join(VERI_KLASORU, 'UrbanSound8K.csv')
audio_dataset_path = os.path.join(VERI_KLASORU, 'audio')

# Veri setinin haritasını oku
metadata = pd.read_csv(csv_path)

# 2. MFCC Özellik Çıkarma Fonksiyonu
def features_extractor(file_name):
    try:
        # Sesi yükle (librosa tüm sesleri mono yapar ve standart formata sokar)
        audio, sample_rate = librosa.load(file_name, res_type='kaiser_fast') 
        # 40 adet frekans bandı özelliğini çıkar
        mfccs_features = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        # Zaman eksenindeki verilerin ortalamasını alarak tek boyutlu bir vektör oluştur
        mfccs_scaled_features = np.mean(mfccs_features.T, axis=0)
        return mfccs_scaled_features
    except Exception as e:
        # GERÇEK HATAYI EKRANA YAZDIRIR
        print(f"Hata detayı ({file_name}): {e}")
        return None 

print("Özellik çıkarımı başlıyor... Bu işlem bilgisayarın hızına göre 10-20 dakika sürebilir.")

# 3. Tüm Veri Setini Döngüye Sokma
extracted_features = []
for index_num, row in metadata.iterrows():
    # Slash karmaşasını önleyen temiz yol birleştirme
    file_name = os.path.join(audio_dataset_path, f"fold{row['fold']}", str(row["slice_file_name"]))
    
    # Sınıf etiketini al (8: Siren, 6: Motor, 1: Korna vs.)
    final_class_labels = row["class"]
    
    # Sesi işle ve diziye ekle
    data = features_extractor(file_name)
    if data is not None:
        extracted_features.append([data, final_class_labels])
        
    # İlerlemeyi görmek için her 1000 dosyada bir bilgi ver
    if index_num % 1000 == 0:
        print(f"İşlenen dosya sayısı: {index_num} / {len(metadata)}")

# GÜVENLİK KONTROLÜ: Eğer hiçbir dosya okunamazsa kodu hatasız durdur
if len(extracted_features) == 0:
    print("\nKRİTİK HATA: Hiçbir ses dosyası işlenemediği için veri seti boş kaldı!")
    print("Lütfen yukarıdaki 'Hata detayı' çıktılarını kontrol et (Eksik kütüphane veya dosya bulunamadı hatası olabilir).")
    sys.exit()

# 4. Veriyi Makine Öğrenmesi Formatına Çevirme
extracted_features_df = pd.DataFrame(extracted_features, columns=['feature', 'class'])

# X: Girdi verileri (MFCC matrisleri), y: Çıktı verileri (Sınıf etiketleri)
X = np.array(extracted_features_df['feature'].tolist())
y = np.array(extracted_features_df['class'].tolist())

# Veriyi eğitim (%80) ve test (%20) olarak ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Modelin Eğitilmesi
print("Veriler hazır. Random Forest modeli eğitiliyor...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1) # n_jobs=-1 tüm çekirdekleri kullanır
model.fit(X_train, y_train)

# 6. Test ve Doğrulama
y_pred = model.predict(X_test)
dogruluk = accuracy_score(y_test, y_pred)
print(f"\nModel Eğitimi Tamamlandı! Başarı Oranı: %{dogruluk * 100:.2f}")

# Detaylı rapor (Sirenleri diğerlerinden ne kadar iyi ayırdığını gösterir)
print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_pred))

# 7. Modeli Dışa Aktarma
joblib.dump(model, os.path.join(KLASOR, 'akilli_tahliye_modeli.pkl'))
print("\nModel 'akilli_tahliye_modeli.pkl' olarak kaydedildi.")