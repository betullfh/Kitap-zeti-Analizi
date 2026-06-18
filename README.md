# Metin Madenciliği ile Kitap Özeti Analizi ve Akıllı Kitap Öneri Sistemi

## Proje Hakkında

Bu proje, kullanıcı tarafından girilen kitap özeti veya hikâye açıklamasına göre veri setindeki kitapları analiz ederek en benzer kitapları öneren içerik tabanlı bir öneri sistemidir.

Sistem, kitap açıklamalarını metin madenciliği yöntemleri ile işleyerek kullanıcı özetine en yakın kitapları belirlemektedir.

---

## Kullanılan Teknolojiler

* Python
* Pandas
* NumPy
* Scikit-Learn
* Tkinter

---

## Kullanılan Yöntemler

### 1. Metin Ön İşleme

Veri seti üzerinde aşağıdaki işlemler uygulanmıştır:

* Eksik verilerin temizlenmesi
* Tekrarlı kayıtların kaldırılması
* Küçük harfe dönüştürme
* Noktalama işaretlerinin temizlenmesi
* Stopword temizleme
* Gereksiz teknik bilgilerin kaldırılması

### 2. TF-IDF

Kitap açıklamaları sayısal vektörlere dönüştürülmüştür.

### 3. Cosine Similarity

Kullanıcı özeti ile kitap açıklamaları arasındaki benzerlik hesaplanmıştır.

### 4. Kitap Önerisi

Benzerlik değeri en yüksek olan ilk 5 kitap kullanıcıya önerilmektedir.

---

## Veri Seti

Projede Türkçe kitap açıklamalarından oluşan veri seti kullanılmıştır.

Veri seti bilgileri:

* Toplam kayıt sayısı: 6823
* Kullanılan kayıt sayısı: 6822
* Kullanılan alanlar:

  * name
  * author
  * book_type
  * explanation

---

## Proje Yapısı

```text
metin/
│
├── app.py
├── main.py
├── final_csv.csv
└── README.md
```

---

## Kurulum

Gerekli kütüphaneleri yükleyin:

```bash
pip install pandas numpy scikit-learn pillow
```

---

## Çalıştırma

Konsol sürümü:

```bash
python main.py
```

Grafiksel arayüz:

```bash
python app.py
```

---

## Örnek Kullanım

Kullanıcı özeti:

```text
İstanbul'da geçen gizemli bir cinayet ve dedektiflerin katilin peşine düştüğü polisiye hikaye
```

Sistem çıktısı:

```text
Şifre
Cinayet Teorisi
İstanbul Hatırası
Cinayet Alfabesi
Doğu Ekspresi'nde Cinayet
```

---

## Sonuç

Bu projede metin madenciliği teknikleri kullanılarak içerik tabanlı bir kitap öneri sistemi geliştirilmiştir. Sistem, kullanıcı tarafından girilen kitap özetlerini analiz ederek veri setindeki en benzer kitapları başarıyla önerebilmektedir.
