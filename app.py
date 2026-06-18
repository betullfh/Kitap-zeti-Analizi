import pandas as pd
import re
import tkinter as tk
from tkinter import scrolledtext, messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================
# 1. Veri Setini Okuma
# ==========================

df = pd.read_csv("final_csv.csv")

df = df[
    [
        "name",
        "author",
        "publisher",
        "publication_year",
        "pages_count",
        "ISBN",
        "book_type",
        "explanation",
        "book_img"
    ]
]

df = df.dropna(subset=["explanation"])
df = df.drop_duplicates(subset=["name", "author"])

# ==========================
# 2. Metin Temizleme
# ==========================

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
    "bülteninden", "kitap", "roman", "romanı", "yazar"
}


def stopword_temizle(metin):
    kelimeler = metin.split()

    temiz_kelimeler = [
        kelime for kelime in kelimeler
        if kelime not in turkce_stopwords and len(kelime) > 2
    ]

    return " ".join(temiz_kelimeler)


df["clean_explanation"] = df["explanation"].apply(metin_temizle)
df["clean_explanation"] = df["clean_explanation"].apply(stopword_temizle)
df = df[df["clean_explanation"].str.len() > 20]

# ==========================
# 3. TF-IDF
# ==========================

tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(df["clean_explanation"])

# ==========================
# 4. Eşleşen Kelimeler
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
            return kelime[:-len(ek)]

    return kelime


def eslesen_kelimeler(kullanici_metin, kitap_metin, max_kelime=10):
    kullanici_kelimeler = kullanici_metin.split()
    kitap_kokleri = {kok_benzeri(kelime) for kelime in kitap_metin.split()}

    ortak = []

    for kelime in kullanici_kelimeler:
        if kok_benzeri(kelime) in kitap_kokleri:
            ortak.append(kelime)

    return list(dict.fromkeys(ortak))[:max_kelime]

# ==========================
# 5. Kitap Öneri Fonksiyonu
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

    return sonuc, temiz_ozet

# ==========================
# 6. Kitap Detay Sayfası
# ==========================

def temiz_deger(deger):
    if pd.isna(deger) or str(deger).strip() == "":
        return "Belirtilmemiş"
    return str(deger)


def kitap_detay_sayfasi(row):
    detay = tk.Toplevel(root)
    detay.title(row["name"])
    detay.geometry("850x700")
    detay.configure(bg="#f4f6f8")

    baslik = tk.Label(
        detay,
        text=row["name"],
        font=("Arial", 18, "bold"),
        bg="#f4f6f8",
        fg="#1f2937",
        wraplength=780
    )
    baslik.pack(pady=(20, 10))

    bilgi_frame = tk.Frame(detay, bg="white", bd=1, relief="solid")
    bilgi_frame.pack(fill="x", padx=25, pady=10)

    bilgiler = [
        ("Yazar", temiz_deger(row["author"])),
        ("Tür", temiz_deger(row["book_type"])),
        ("Yayınevi", temiz_deger(row["publisher"])),
        ("Yayın Yılı", temiz_deger(row["publication_year"])),
        ("Sayfa Sayısı", temiz_deger(row["pages_count"])),
        ("ISBN", temiz_deger(row["ISBN"])),
        ("Kapak Görsel Linki", temiz_deger(row["book_img"]))
    ]

    for etiket, deger in bilgiler:
        satir = tk.Frame(bilgi_frame, bg="white")
        satir.pack(fill="x", padx=15, pady=4)

        tk.Label(
            satir,
            text=f"{etiket}:",
            font=("Arial", 10, "bold"),
            width=18,
            anchor="w",
            bg="white",
            fg="#111827"
        ).pack(side="left")

        tk.Label(
            satir,
            text=deger,
            font=("Arial", 10),
            anchor="w",
            bg="white",
            fg="#374151",
            wraplength=600,
            justify="left"
        ).pack(side="left")

    ozet_label = tk.Label(
        detay,
        text="Kitap Açıklaması",
        font=("Arial", 13, "bold"),
        bg="#f4f6f8",
        fg="#1f2937"
    )
    ozet_label.pack(anchor="w", padx=25, pady=(15, 5))

    ozet_text = scrolledtext.ScrolledText(
        detay,
        width=95,
        height=20,
        font=("Arial", 10),
        wrap=tk.WORD,
        bg="white",
        fg="#111827"
    )
    ozet_text.pack(padx=25, pady=5)
    ozet_text.insert(tk.END, temiz_deger(row["explanation"]))
    ozet_text.config(state="disabled")

# ==========================
# 7. Arayüz İşlemleri
# ==========================

def oner_butonu():
    kullanici_ozeti = input_text.get("1.0", tk.END).strip()

    if not kullanici_ozeti:
        messagebox.showwarning("Uyarı", "Lütfen kitap özeti giriniz.")
        return

    sonuc, temiz_ozet = kitap_oner(kullanici_ozeti)

    output_text.config(state="normal")
    output_text.delete("1.0", tk.END)

    output_text.insert(tk.END, "ÖNERİLEN KİTAPLAR\n", "header")
    output_text.insert(tk.END, "=" * 80 + "\n\n")

    for i, (_, row) in enumerate(sonuc.iterrows(), start=1):
        ortak = eslesen_kelimeler(
            temiz_ozet,
            row["clean_explanation"]
        )

        ozet = str(row["explanation"])
        if len(ozet) > 350:
            ozet = ozet[:350] + "..."

        tag_name = f"book_{i}"

        output_text.insert(tk.END, f"{i}. {row['name']}\n", tag_name)
        output_text.tag_config(
            tag_name,
            foreground="#2563eb",
            underline=True,
            font=("Arial", 11, "bold")
        )
        output_text.tag_bind(
            tag_name,
            "<Button-1>",
            lambda e, r=row.copy(): kitap_detay_sayfasi(r)
        )

        output_text.insert(tk.END, f"Yazar: {row['author']}\n")
        output_text.insert(tk.END, f"Tür: {row['book_type']}\n")
        output_text.insert(tk.END, f"Benzerlik Oranı: %{row['benzerlik'] * 100:.2f}\n")

        if ortak:
            output_text.insert(tk.END, f"Eşleşen Kelimeler: {', '.join(ortak)}\n")
        else:
            output_text.insert(tk.END, "Eşleşen Kelimeler: Bulunamadı\n")

        output_text.insert(tk.END, f"Özet: {ozet}\n")
        output_text.insert(tk.END, "\n" + "-" * 80 + "\n\n")

    output_text.config(state="disabled")


def temizle_butonu():
    input_text.delete("1.0", tk.END)
    output_text.config(state="normal")
    output_text.delete("1.0", tk.END)
    output_text.config(state="disabled")

# ==========================
# 8. Tkinter Arayüzü
# ==========================

root = tk.Tk()
root.title("Kitap Özeti Analizi ve Akıllı Kitap Öneri Sistemi")
root.geometry("1050x800")
root.configure(bg="#eef2f7")

title_label = tk.Label(
    root,
    text="Metin Madenciliği ile Kitap Özeti Analizi ve Akıllı Kitap Öneri Sistemi",
    font=("Arial", 17, "bold"),
    bg="#eef2f7",
    fg="#111827"
)
title_label.pack(pady=(18, 5))

subtitle_label = tk.Label(
    root,
    text="Kitap açıklamasını girin; sistem TF-IDF ve Cosine Similarity ile en benzer kitapları önersin.",
    font=("Arial", 10),
    bg="#eef2f7",
    fg="#4b5563"
)
subtitle_label.pack(pady=(0, 15))

input_frame = tk.Frame(root, bg="white", bd=1, relief="solid")
input_frame.pack(fill="x", padx=25, pady=5)

input_label = tk.Label(
    input_frame,
    text="Kitap Özeti / Arka Kapak Yazısı:",
    font=("Arial", 11, "bold"),
    bg="white",
    fg="#111827"
)
input_label.pack(anchor="w", padx=15, pady=(10, 5))

input_text = scrolledtext.ScrolledText(
    input_frame,
    height=7,
    font=("Arial", 10),
    wrap=tk.WORD,
    bg="#ffffff",
    fg="#111827"
)
input_text.pack(fill="x", padx=15, pady=(0, 12))

button_frame = tk.Frame(root, bg="#eef2f7")
button_frame.pack(pady=12)

oner_button = tk.Button(
    button_frame,
    text="Kitap Öner",
    command=oner_butonu,
    width=20,
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    font=("Arial", 10, "bold"),
    relief="flat",
    padx=8,
    pady=6
)
oner_button.grid(row=0, column=0, padx=10)

temizle_button = tk.Button(
    button_frame,
    text="Temizle",
    command=temizle_butonu,
    width=20,
    bg="#ef4444",
    fg="white",
    activebackground="#dc2626",
    activeforeground="white",
    font=("Arial", 10, "bold"),
    relief="flat",
    padx=8,
    pady=6
)
temizle_button.grid(row=0, column=1, padx=10)

output_frame = tk.Frame(root, bg="white", bd=1, relief="solid")
output_frame.pack(fill="both", expand=True, padx=25, pady=(5, 20))

output_label = tk.Label(
    output_frame,
    text="Öneri Sonuçları",
    font=("Arial", 11, "bold"),
    bg="white",
    fg="#111827"
)
output_label.pack(anchor="w", padx=15, pady=(10, 5))

output_text = scrolledtext.ScrolledText(
    output_frame,
    height=24,
    font=("Arial", 10),
    wrap=tk.WORD,
    bg="#ffffff",
    fg="#111827",
    cursor="arrow"
)
output_text.pack(fill="both", expand=True, padx=15, pady=(0, 15))
output_text.tag_config("header", font=("Arial", 12, "bold"), foreground="#111827")
output_text.config(state="disabled")

root.mainloop()