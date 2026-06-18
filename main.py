import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



df = pd.read_csv("final_csv.csv")

df = df[["name", "author", "book_type", "explanation"]]
df = df.dropna(subset=["explanation"])
df = df.drop_duplicates(subset=["name", "author"])

print("Veri seti boyutu:", df.shape)



def metin_temizle(metin):
    metin = str(metin)

    kesilecekler = [
        "(Tanıtım Bülteninden)",
        "Tanıtım Bülteninden",
        "İnce Kapak",
        "Sayfa Sayısı",
        "Baskı Yılı",
        "Dili:",
        "Yayınevi:"
    ]

    for ifade in kesilecekler:
        if ifade in metin:
            metin = metin.split(ifade)[0]

    metin = metin.lower()
    metin = re.sub(r"[^a-zçğıöşü\s]", " ", metin)
    metin = re.sub(r"\s+", " ", metin).strip()

    return metin

df["clean_explanation"] = df["explanation"].apply(metin_temizle)



turkce_stopwords = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o",
    "da", "de", "ki", "mi", "mı", "mu", "mü",
    "için", "gibi", "çok", "daha", "en", "olan",
    "olarak", "her", "bazı", "ama", "fakat", "ancak",
    "ya", "hem", "ne", "kadar", "sonra", "tüm", "tek",
    "şey", "ın", "in", "nın", "nin", "ise", "onu", "var",
    "hiç", "biri", "kendi",

    "sayfa", "sayısı", "baskı", "yılı", "dili",
    "türkçe", "yayınevi", "yayınları", "tanıtım",
    "bülteninden", "kitap", "roman", "romanı", "yazar", "olmak"
}

def stopword_temizle(metin):
    kelimeler = metin.split()

    temiz_kelimeler = [
        kelime for kelime in kelimeler
        if kelime not in turkce_stopwords and len(kelime) > 2
    ]

    return " ".join(temiz_kelimeler)

df["clean_explanation"] = df["clean_explanation"].apply(stopword_temizle)

df = df[df["clean_explanation"].str.len() > 20]

# ==========================
# 4. TF-IDF Özellik Çıkarımı
# ==========================

tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(df["clean_explanation"])

print("\nTF-IDF Matris Boyutu:")
print(tfidf_matrix.shape)


kelime_skorlari = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
kelimeler = tfidf.get_feature_names_out()
en_iyi = kelime_skorlari.argsort()[::-1][:20]

print("\nEn Önemli 20 Kelime:\n")

for i in en_iyi:
    print(kelimeler[i], round(kelime_skorlari[i], 2))

# ==========================
# 6. Eşleşen Kelimeleri Bul
# ==========================

def kok_benzeri(kelime):
    ekler = [
        "ları", "leri", "lar", "ler",
        "ımız", "imiz", "umuz", "ümüz",
        "mız", "miz", "muz", "müz",
        "dan", "den", "tan", "ten",
        "da", "de", "ta", "te",
        "ın", "in", "un", "ün",
        "ı", "i", "u", "ü"
    ]

    for ek in ekler:
        if kelime.endswith(ek) and len(kelime) > len(ek) + 2:
            kelime = kelime[:-len(ek)]
            break

    return kelime

def eslesen_kelimeler(kullanici_metin, kitap_metin, max_kelime=10):
    kullanici_kelimeler = kullanici_metin.split()
    kitap_kelimeler = kitap_metin.split()

    kitap_kokleri = {kok_benzeri(kelime) for kelime in kitap_kelimeler}

    ortak = []

    for kelime in kullanici_kelimeler:
        kok = kok_benzeri(kelime)

        if kok in kitap_kokleri:
            ortak.append(kelime)

    return list(dict.fromkeys(ortak))[:max_kelime]

# ==========================
# 7. Kitap Öneri Sistemi
# ==========================

def kitap_oner(kullanici_ozeti, adet=5):
    temiz_ozet = metin_temizle(kullanici_ozeti)
    temiz_ozet = stopword_temizle(temiz_ozet)

    kullanici_vec = tfidf.transform([temiz_ozet])

    benzerlikler = cosine_similarity(
        kullanici_vec,
        tfidf_matrix
    ).flatten()

    sonuc = df.copy()
    sonuc["benzerlik"] = benzerlikler

    sonuc = sonuc.sort_values(
        "benzerlik",
        ascending=False
    ).head(adet)

    print("\nÖnerilen Kitaplar:\n")

    for i, (_, row) in enumerate(sonuc.iterrows(), start=1):
        ortak = eslesen_kelimeler(
            temiz_ozet,
            row["clean_explanation"]
        )

        ozet = str(row["explanation"])

        if len(ozet) > 300:
            ozet = ozet[:300] + "..."

        print(f"{i}. {row['name']}")
        print(f"   Yazar: {row['author']}")
        print(f"   Tür: {row['book_type']}")
        print(f"   Benzerlik Skoru: {row['benzerlik']:.4f}")
        print(f"   Benzerlik Oranı: %{row['benzerlik'] * 100:.2f}")

        if ortak:
            print(f"   Eşleşen Kelimeler: {', '.join(ortak)}")
        else:
            print("   Eşleşen Kelimeler: Bulunamadı")

        print(f"   Özet: {ozet}")
        print("\n" + "-" * 80 + "\n")

# ==========================
# 8. Kullanıcı Girişi
# ==========================

print("\n--- Kitap Öneri Sistemi ---")
kullanici_ozeti = input("Kitap özeti gir: ")
kitap_oner(kullanici_ozeti)