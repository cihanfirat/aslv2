1. Veri Toplama (data_collector.py)
   Modeli eğitmek için kendi veri setinizi oluşturmanız gerekir.

data_collector.py dosyasını açın.

HARF değişkenini, kaydetmek istediğiniz harf veya işaret ile değiştirin (Örn: 'A', 'B').

Kodu çalıştırın:
python data_collector.py

Kamera açılacaktır. Elinizi gösterin ve hazırsanız 'S' tuşuna basarak kaydı başlatın.

Sistem 300 örnek topladıktan sonra duracaktır. Farklı harfler için bu işlemi tekrarlayın. Veriler isaret_dili_verisi.csv dosyasına kaydedilecektir.

2. Model Eğitimi
   model.ipynb

3. Canlı Tahmin Uygulaması (app.py)
   Eğitilmiş modeliniz hazır olduğunda web uygulamasını başlatabilirsiniz.

Uygulamayı çalıştırın:
python app.py

Tarayıcınızda http://127.0.0.1:5000 adresine gidin.

Kameranızdan gelen görüntü üzerinde modelin tahminlerini görebilirsiniz.

Model Dosyaları: app.py çalıştırıldığında dizinde landmark_model.h5 (model ağırlıkları) ve classes.npy (sınıf isimleri) dosyalarının olduğundan emin olun.
