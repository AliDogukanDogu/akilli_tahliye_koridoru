import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fft import fft, fftfreq

# 1. Ses dosyasını yükle
# Kullanım: python frekans.py ses_dosyasi.wav  (verilmezse bu klasördeki siren_test.wav okunur)
ses_yolu = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'siren_test.wav')
sample_rate, data = wavfile.read(ses_yolu)

# Eğer ses stereo ise (çift kanal), tek kanala (mono) düşür
if len(data.shape) > 1:
    data = data[:, 0]

# Zaman dizisini oluştur (X ekseni için)
duration = len(data) / sample_rate
time = np.linspace(0., duration, len(data))

# 2. Hızlı Fourier Dönüşümü (FFT) Uygulama
# N = toplam örnek sayısı
N = len(data)

# FFT işlemini gerçekleştir ve normalize et
yf = fft(data)
xf = fftfreq(N, 1 / sample_rate)

# Sadece pozitif frekansları al (Nyquist teoremine göre yarısı yeterlidir)
positive_freqs = xf[:N//2]
positive_amplitudes = np.abs(yf[:N//2]) * (2.0/N)

# 3. Görselleştirme (Zaman ve Frekans Düzlemleri)
plt.figure(figsize=(12, 6))

# Birinci Grafik: Zaman Düzlemi (Dalga Formu)
plt.subplot(2, 1, 1)
plt.plot(time, data, color='blue')
plt.title('Zaman Düzlemi: Orijinal Siren Sesi')
plt.xlabel('Zaman (Saniye)')
plt.ylabel('Genlik (Amplitude)')
plt.grid(True)

# İkinci Grafik: Frekans Düzlemi (FFT Spektrumu)
plt.subplot(2, 1, 2)
plt.plot(positive_freqs, positive_amplitudes, color='red')
plt.title('Frekans Düzlemi: FFT Spektrumu')
plt.xlabel('Frekans (Hz)')
plt.ylabel('Genlik (Şiddet)')
plt.xlim(0, 3000) # İnsan işitme aralığının alt kısmı ve siren frekanslarına (0-3000 Hz) odaklan
plt.grid(True)

plt.tight_layout()
plt.show()