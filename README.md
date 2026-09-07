# Job Fraud Detection with BERT and BiLSTM Experiments

**Bintang Hutagalung**

Saya menguji dua formulasi klasifikasi teks untuk membedakan lowongan kerja legitimate dan fraudulent. Keduanya memakai `bert-base-uncased` sebagai representasi bahasa, tetapi cara representasi BERT diteruskan ke BiLSTM berbeda. Satu eksperimen meneruskan sequence output BERT ke BiLSTM, sedangkan eksperimen lain mengambil CLS embedding terlebih dahulu, melakukan SMOTE pada embedding training, lalu memasukkannya ke dua BiLSTM. Saya mempertahankan kedua eksperimen karena perbedaannya material terhadap apa yang sebenarnya dipelajari model, termasuk kegagalan implementasi yang membuat salah satu notebook tidak menghasilkan evaluasi klasifikasi yang valid.

## Data yang tercatat dalam eksperimen

Output notebook mencatat 17.880 lowongan, terdiri dari 17.014 label `f` dan 866 label `t`. Jumlah tersebut sama dengan Employment Scam Aegean Dataset (EMSCAD), yang dilaporkan berisi 17.014 lowongan legitimate dan 866 fraudulent dari periode 2012–2014 [1]. Kecocokan jumlah dan distribusi kelas sangat kuat, tetapi file `DataSet.csv` tidak tersedia di repository ini dan tidak ada checksum atau metadata sumber yang tersimpan. Karena itu, saya tidak menyatakan bahwa file lokal yang pernah digunakan sudah diverifikasi byte-for-byte sebagai rilis asli EMSCAD.

Proporsi kelas fraudulent yang tercatat adalah

```math
\pi =
\frac{866}{17880}
\approx 0.0484
```

atau sekitar 4,84%. Ketimpangan ini membuat accuracy saja tidak cukup untuk membaca performa klasifikasi. Precision-recall curve lebih informatif ketika kelas positif jauh lebih jarang daripada kelas negatif karena precision secara langsung memasukkan false positive ke dalam evaluasi kelas positif [5].

Teks dibentuk dari beberapa field lowongan. Eksperimen sequence BERT memakai `title`, `company_profile`, `description`, `requirements`, dan `benefits`, sedangkan eksperimen CLS embedding menambahkan `location` dan `department`. Perbedaan field ini berarti kedua eksperimen tidak bisa diperlakukan sebagai perbandingan model yang terkontrol; input informasinya juga berbeda.

## Representasi teks

Pembersihan teks menghapus HTML, punctuation atau karakter non-word tertentu, menormalkan whitespace, dan mengubah huruf menjadi lowercase. `bert-base-uncased` sendiri merupakan BERT berbahasa Inggris yang tidak membedakan casing dan memiliki sekitar 110 juta parameter [2], [6]. BERT dirancang untuk menghasilkan representasi bidirectional dari konteks token [2]. Penghapusan informasi sebelum tokenizer BERT karena itu bukan langkah yang otomatis menguntungkan; efek pembersihan tersebut tidak dibandingkan dengan input yang lebih dekat ke teks asli.

Token sequence dibatasi sebelum masuk ke BERT. Eksperimen notebook menggunakan panjang maksimum 256 token, sedangkan eksperimen CLS menggunakan 128 token. Lowongan kerja dapat memuat deskripsi, persyaratan, profil perusahaan, dan benefits dalam satu string, sehingga truncation berpotensi membuang bagian teks yang membawa informasi. Project ini belum mengukur berapa proporsi dokumen yang terpotong atau apakah informasi fraud lebih sering berada di bagian yang hilang.

## Sequence BERT + BiLSTM experiment

Eksperimen notebook meneruskan `last_hidden_state` BERT berukuran 256 token × 768 fitur ke Bidirectional LSTM. Secara bentuk tensor, formulasi ini memang memberi LSTM sebuah sequence. LSTM dirancang untuk memproses dependensi sepanjang urutan melalui state yang diperbarui pada setiap timestep [3].

Masalah fatal terjadi sebelum training. Target yang tercatat sebagai `f` dan `t` dikonversi menggunakan `pd.to_numeric(..., errors='coerce')`, kemudian seluruh nilai yang gagal dikonversi diisi dengan 0. Output notebook setelah langkah tersebut mencatat satu-satunya kelas sebagai 0 untuk seluruh 17.880 observasi. Artinya, task klasifikasi dua kelas hilang sebelum model dilatih. Training log yang sempat tersimpan juga mencatat AUC, precision, dan recall sebesar 0 pada bagian epoch pertama; angka itu bukan performa fraud detector dan tidak saya gunakan sebagai hasil.

Ada masalah lain pada konstruksi model. `TFBertModel` dipanggil melalui `Lambda` yang menangkap objek BERT dari luar graph model. Model summary notebook hanya mencatat 918.785 parameter, sementara `bert-base-uncased` memiliki sekitar 110 juta parameter [6]. BERT tidak muncul sebagai layer dengan bobotnya sendiri pada summary tersebut. Berdasarkan model yang benar-benar tersusun, saya tidak menyebut eksperimen ini end-to-end BERT fine-tuning.

Notebook juga tidak memiliki hasil test yang selesai dan dapat dipercaya. Sel evaluasi tidak menghasilkan classification report yang valid. Karena target sudah rusak, menjalankan sel evaluasi tanpa memperbaiki label tidak akan memperbaiki masalah substantif tersebut.

## CLS embedding + SMOTE + BiLSTM experiment

Eksperimen Python yang lain memisahkan data menjadi 80% training dan 20% test sebelum SMOTE. Teks ditokenisasi sampai 128 token dan BERT dipakai untuk mengambil CLS embedding berdimensi 768. SMOTE kemudian diterapkan hanya pada embedding training, bukan pada test set. Ini menghindari bentuk leakage paling langsung berupa pembuatan synthetic training point dari observasi test.

SMOTE membentuk sampel minoritas sintetis melalui interpolasi antartetangga [4]. Untuk titik minoritas $x_i$, salah satu bentuk dasarnya adalah

```math
x_{new} =
x_i +
\lambda
\left(
x_z - x_i
\right)
```

dengan $x_z$ sebagai minority neighbor dan $0 \leq \lambda \leq 1$. Dalam project ini operasi tersebut dilakukan pada ruang CLS embedding, bukan pada teks asli. Synthetic vector yang dihasilkan dapat dipakai sebagai titik numerik untuk classifier, tetapi project belum menguji apakah interpolasi di ruang CLS mempertahankan struktur lokal yang relevan terhadap fraud classification. Saya tidak menganggap penggunaan SMOTE pada embedding otomatis benar hanya karena library menerima input numerik tersebut.

Setelah SMOTE, embedding 2D diubah menjadi tensor dengan satu timestep:

```math
X \in \mathbb{R}^{N \times 1 \times 768}
```

Ini adalah kelemahan arsitektur utama. Dengan $T=1$, setiap LSTM hanya menerima satu langkah waktu, sehingga tidak ada urutan antartoken yang dapat dipelajari oleh recurrent transition. BiLSTM pada bagian ini beroperasi pada satu CLS vector, bukan pada sequence token BERT. Karena itu nama “BERT + LSTM” benar secara komponen software, tetapi tidak berarti LSTM sedang memodelkan dependensi sequential dari teks.

Model menggunakan sigmoid untuk menghasilkan probabilitas kelas fraudulent dan binary cross-entropy sebagai loss. Jika $p_i$ adalah probabilitas prediksi dan $y_i \in \{0,1\}$ adalah label, loss rata-ratanya dapat ditulis sebagai

```math
L =
-\frac{1}{N}
\sum_{i=1}^{N}
\left[
y_i \log(p_i)
+
(1-y_i)\log(1-p_i)
\right]
```

Threshold prediksi ditetapkan pada 0,5 tanpa analisis threshold. Karena prevalence kelas fraudulent rendah, threshold tersebut tidak boleh disebut optimal tanpa membandingkan trade-off precision dan recall.

Validation split sebesar 10% dibuat setelah SMOTE diterapkan pada seluruh training embedding. Akibatnya, validation set internal tidak lagi merupakan holdout dari distribusi training asli; ia berasal dari data yang sudah di-resample dan dapat mengandung synthetic observations. Early stopping memilih epoch berdasarkan `val_auc` dari validation tersebut. Test set tetap terpisah, tetapi kualitas pemilihan epoch tidak dapat dinilai sebagai validasi natural-distribution yang bersih.

## Evaluasi yang direncanakan dan hasil yang tersedia

Script menghitung classification report, confusion matrix, ROC curve, dan precision-recall curve pada test set. Precision untuk kelas fraudulent adalah

```math
P =
\frac{TP}
{TP + FP}
```

sedangkan recall adalah

```math
R =
\frac{TP}
{TP + FN}
```

Precision menjawab berapa bagian prediksi fraudulent yang benar, sedangkan recall menjawab berapa bagian lowongan fraudulent yang berhasil ditemukan. Keduanya diperlukan karena kesalahan false positive dan false negative tidak terlihat dari accuracy saja. Script juga menggambar baseline precision-recall berdasarkan prevalence kelas positif pada test set.

Tidak ada output training final, classification report, confusion matrix, ROC-AUC, PR-AUC, atau model artifact dari eksperimen CLS yang tersedia pada file yang saya terima. Saya tidak mengarang nilainya. Repository ini karena itu mendokumentasikan experiment design dan failure mode yang dapat diverifikasi dari source, bukan mengklaim performa model yang belum memiliki output terverifikasi.

## Implementation issues that block clean reproduction

Eksperimen Python mengimpor Google Colab dan melakukan `drive.mount('/content/drive')`, tetapi dataset dibaca dari path Windows `G:/My Drive/DataSet.csv`. Kedua path tersebut berasal dari environment berbeda. Script tidak dapat menggunakan path `G:` pada runtime Colab standar tanpa perubahan lokasi data.

Versi Python, TensorFlow, Transformers, scikit-learn, dan package lain tidak dicatat. Notebook juga memperlihatkan warning terkait TensorFlow/Keras ketika memuat BERT. `requirements.txt` hanya mencatat nama dependency yang terlihat dari source; file tersebut bukan lockfile dan tidak merekonstruksi environment asli secara presisi.

Model dan gambar yang disebut source tidak dimasukkan ke repository karena artifact tersebut tidak tersedia sebagai hasil yang dapat diverifikasi. File dataset juga tidak dimasukkan sampai provenance dan hak redistribusinya dipastikan. Menaruh model, grafik, atau angka buatan hanya agar repository terlihat lengkap akan mengaburkan keadaan project yang sebenarnya.

## Repository contents

```text
job-fraud-bert-bilstm-experiments/
├── README.md
├── requirements.txt
├── .gitignore
└── experiments/
    ├── bert_sequence_bilstm.ipynb
    └── bert_cls_bilstm_smote.py
```

`bert_sequence_bilstm.ipynb` menyimpan eksperimen yang memproses full BERT token sequence tetapi memiliki kerusakan target. `bert_cls_bilstm_smote.py` menyimpan eksperimen CLS embedding, SMOTE, dan BiLSTM satu-timestep. Keduanya saya pertahankan karena menjawab pertanyaan arsitektur yang berbeda dan memiliki failure mode yang berbeda.

## References

[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, “Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset,” *Future Internet*, vol. 9, no. 1, Art. no. 6, 2017, doi: 10.3390/fi9010006. [Online]. Available: https://doi.org/10.3390/fi9010006

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” in *Proc. 2019 Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, Minneapolis, MN, USA, 2019, pp. 4171–4186, doi: 10.18653/v1/N19-1423. [Online]. Available: https://doi.org/10.18653/v1/N19-1423

[3] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735. [Online]. Available: https://doi.org/10.1162/neco.1997.9.8.1735

[4] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic Minority Over-sampling Technique,” *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953. [Online]. Available: https://doi.org/10.1613/jair.953

[5] T. Saito and M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432. [Online]. Available: https://doi.org/10.1371/journal.pone.0118432

[6] Hugging Face, “BERT base model (uncased),” *Hugging Face Model Hub*. [Online]. Available: https://huggingface.co/google-bert/bert-base-uncased. [Accessed: Sep. 8, 2026].
