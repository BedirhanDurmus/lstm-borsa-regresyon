# PyTorch LSTM ile Borsa Verisinde Zaman Serisi Regresyonu

Bu proje, yapay sinir ağlarından **LSTM (Long Short-Term Memory)** mimarisini kullanarak borsa kapanış fiyatı (`Close`) üzerinde **tek değişkenli zaman serisi regresyonu** gerçekleştiren, sızıntısız (leakage-free) ve deneysel karşılaştırmalı bir PyTorch çalışmasıdır.

## Proje Kapsamı

1. **Veri Toplama ve EDA:** `yfinance` ile 5 yıllık günlük `AAPL` kapanış verisi (1.254 iş günü, 0 eksik değer) çekilir ve tekrarlanabilirlik için `data/aapl_close.csv` olarak kaydedilir. *(Notebook içinde tek parametreyle `THYAO.IS`, `XU100.IS` gibi BIST hisselerine geçilebilir.)*
2. **Sızıntısız Ön İşleme:** Kronolojik `%70 / %15 / %15` (Eğitim / Doğrulama / Test) bölmesi uygulanır; ölçekleyiciler (`MinMaxScaler` / `StandardScaler`) **yalnızca eğitim setine `fit` edilir**.
3. **Kayan Pencere (Sliding Window):** Geçmiş `60` iş gününün verisinden bir sonraki iş gününün (`t + 1`) tahmini yapılır.
4. **Ekstrapolasyon Analizi ve Log-Getiri Çözümü:** Ham fiyat serisi test döneminde yeni zirvelere çıktığında oluşan ölçek dışı sapma (`R² = -0.2311`) gösterilir ve durağan **günlük log-getiri** ($r_t = \ln(P_t / P_{t-1})$) yaklaşımıyla çözülür.
5. **Mimari Karşılaştırması:** Aynı veri ve eğitim protokolü altında `MLP`, `SimpleRNN`, `GRU`, `LSTM` ve `Naive Baseline` ($\hat{y}_t = y_{t-1}$) karşılaştırılır.
6. **Hiperparametre Deneyi:** Farklı pencere uzunluğu (`seq_len = 20, 60`) ve gizli katman boyutu (`hidden_size = 32, 64`) kombinasyonları test edilir.

## Proje Yapısı

```text
.
├── lstm_borsa_regresyon.ipynb   # Ana çalışma notebook'u (kod, açıklamalar, 7 grafik)
├── data/
│   └── aapl_close.csv           # Yerel veri yedeği (5 yıllık günlük kapanış)
├── requirements.txt             # Doğrulanmış Python paket sürümleri
├── .gitignore
└── README.md
```

## Özet Test Sonuçları (`AAPL`, 189 İş Günü Test Dönemi)

### Ham Fiyat vs Durağan Log-Getiri

| Model | RMSE | MAE | MAPE (%) | R² | Yön Doğruluğu (%) |
|---|---:|---:|---:|---:|---:|
| LSTM (Ham Fiyat) | 34.2125 | 30.3713 | 9.3263 | -0.2311 | 48.15 |
| **LSTM (Log-Getiri / Durağan)** | **5.0185** | **3.7018** | **1.1935** | **0.9735** | **52.38** |
| Naive Baseline ($\hat{y}_t = y_{t-1}$) | 5.0309 | 3.7107 | 1.1962 | 0.9734 | 0.00* |

### Yapay Sinir Ağı Mimarileri Karşılaştırması (Log-Getiri, `seq_len=60`)

| Model | Parametre | RMSE | MAE | MAPE (%) | R² | Yön Doğruluğu (%) |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 6.017 | 5.0458 | 3.7526 | 1.2104 | 0.9732 | 52.91 |
| SimpleRNN | 12.673 | 5.0062 | 3.6962 | 1.1918 | 0.9736 | 51.32 |
| GRU | 37.889 | 5.0247 | 3.7001 | 1.1930 | 0.9734 | 48.68 |
| LSTM | 50.497 | 5.0185 | 3.7018 | 1.1935 | 0.9735 | 52.38 |

*\*Naive Baseline her gün sıfır değişim öngördüğü için yön tahmini üretmez.*

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
jupyter notebook lstm_borsa_regresyon.ipynb
```

> **Sorumluluk Reddi:** Bu proje yalnızca eğitim ve yapay sinir ağları zaman serisi modelleme metodolojisini inceleme amaçlıdır; yatırım tavsiyesi değildir.
