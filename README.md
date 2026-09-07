# Fraudulent Job Posting Classification with BERT, BiLSTM, and CNN

**Bintang Hutagalung | Data Scientist**

Repository ini mendokumentasikan eksperimen klasifikasi biner untuk membedakan lowongan kerja fraudulent dan non-fraudulent dari teks lowongan. Representasi kontekstual dari `bert-base-uncased` diteruskan ke dua classifier head yang diuji secara terpisah: Bidirectional LSTM dan CNN dengan tiga ukuran kernel. Tujuan awal eksperimen adalah membandingkan kedua arsitektur menggunakan loss, accuracy, ROC AUC, precision, dan recall.

Eksperimen menghasilkan angka evaluasi yang tersimpan di notebook, tetapi angka tersebut tidak cukup valid untuk dipakai sebagai klaim performa model. Masalah utamanya terjadi sebelum training: pembacaan CSV dengan `quoting=3` mengubah struktur data sehingga banyak potongan teks berpindah ke kolom yang salah dan sebagian besar label tidak lagi terbaca sebagai `f` atau `t`. Setelah label dipetakan ke 0 dan 1 lalu nilai label kosong dibuang, hanya 244 observasi yang tersisa. Karena kegagalan parsing tersebut memengaruhi data yang masuk ke seluruh pipeline, hasil model di repository ini saya perlakukan sebagai hasil eksperimen yang terdokumentasi, bukan estimasi performa sistem deteksi fraud yang dapat digeneralisasi.

## Pertanyaan yang diuji

Eksperimen ini mencoba menjawab dua pertanyaan. Pertama, apakah representasi teks dari BERT yang diteruskan ke BiLSTM dapat membedakan lowongan fraudulent dari non-fraudulent. Kedua, bagaimana hasilnya dibandingkan dengan representasi BERT yang diteruskan ke CNN multi-kernel pada data dan split yang sama. Perbandingan ini hanya dapat dianggap sah jika data masuk benar, prosedur validasi independen, dan jumlah contoh pada kelas positif memadai. Tiga syarat tersebut belum terpenuhi pada run yang tersimpan.

## Data yang masuk ke eksperimen

Skema yang terlihat sebelum pembacaan ulang CSV memuat kolom seperti `title`, `location`, `department`, `company_profile`, `description`, `requirements`, `benefits`, dan `fraudulent`. Susunan ini konsisten dengan Employment Scam Aegean Dataset (EMSCAD), dataset lowongan kerja yang dilaporkan berisi 17.014 lowongan legitimate dan 866 fraudulent dari periode 2012 sampai 2014 [1]. File `DataSet.csv` tidak disertakan dalam repository ini, sehingga provenance dan jumlah baris file lokal tidak dapat diverifikasi hanya dari repository.

Run yang menjadi dasar hasil model tidak mempertahankan struktur tersebut. `pd.read_csv` dijalankan kembali dengan `quoting=3`, lalu output notebook melaporkan 473.852 baris, 472.752 nilai kosong pada `fraudulent`, dan ratusan nilai teks yang salah terbaca sebagai label. Setelah hanya `f` dan `t` dipetakan ke label numerik, tersisa 238 observasi kelas 0 dan 6 observasi kelas 1. Split 70:30 menghasilkan 166 non-fraud dan 4 fraud pada training set, serta 72 non-fraud dan 2 fraud pada test set.

Distribusi training yang dipakai untuk menghitung class weight adalah sangat ekstrem. Bobot kelas dihitung dengan

```math
w_c = \frac{N}{2N_c}
```

dengan $N$ sebagai jumlah observasi training dan $N_c$ sebagai jumlah observasi pada kelas $c$. Untuk run ini, bobot yang tercatat adalah $w_0 = 0.5120$ dan $w_1 = 21.25$. Class weighting mengubah kontribusi loss dari masing-masing kelas, tetapi tidak memperbaiki informasi yang sudah hilang akibat parsing dan tidak menambah variasi empiris dari hanya empat contoh fraud di training set.

## Representasi teks dan preprocessing

Lima kolom teks digabungkan: `title`, `company_profile`, `description`, `requirements`, dan `benefits`. Pipeline mengisi missing text dengan string kosong, mengubah huruf menjadi lowercase, membersihkan HTML, menghapus simbol dan angka, merapikan whitespace, lalu menggabungkan kelima kolom menjadi satu teks. Tokenisasi menggunakan `BertTokenizer` dari `bert-base-uncased` dengan panjang maksimum 256 token, padding sampai panjang maksimum, dan truncation untuk teks yang lebih panjang [2].

Lowercasing konsisten dengan checkpoint uncased yang dipakai. Penghapusan angka dan simbol belum mempunyai pembuktian empiris di eksperimen ini. Pada konteks fraudulent job posting, angka, format kompensasi, tanda baca, URL, atau pola kontak dapat saja membawa informasi; membuangnya sebelum model melihat teks berpotensi menghilangkan sinyal. Karena tidak ada ablation study, saya tidak mengklaim langkah tersebut meningkatkan model.

## Arsitektur yang diuji

BERT menghasilkan hidden state berdimensi 768 untuk setiap posisi token. Pada cabang BiLSTM, urutan tersebut diteruskan ke Bidirectional LSTM dengan 128 unit, dropout 0,3, global max pooling, dense layer 128 unit dengan ReLU, dropout kedua, lalu sigmoid untuk probabilitas kelas fraud. LSTM dirancang untuk mempelajari dependensi urutan melalui mekanisme state dan gating [3].

Cabang CNN menerapkan tiga `Conv1D` paralel dengan 128 filter dan kernel berukuran 3, 4, dan 5. Hasil masing-masing cabang melewati max pooling, digabungkan, diberi dropout 0,3, lalu dipadatkan dengan global max pooling dan dense layer sebelum sigmoid. Penggunaan convolution dengan beberapa ukuran filter memiliki dasar dalam text classification karena filter dapat menangkap pola lokal dengan panjang berbeda [4]. Eksperimen ini tidak menguji apakah ukuran 3, 4, dan 5 merupakan konfigurasi terbaik untuk dataset ini.

Kedua model menggunakan Adam dengan learning rate $2 \times 10^{-5}$ dan binary cross-entropy. Untuk observasi $i$ dengan label $y_i$ dan probabilitas fraud $p_i$, binary cross-entropy dapat ditulis sebagai

```math
L = -\frac{1}{N}\sum_{i=1}^{N}\left(y_i\log(p_i) + (1-y_i)\log(1-p_i)\right)
```

Output BERT dipanggil dari dalam Keras `Lambda`. Ringkasan model yang tersimpan mencatat 951.553 trainable parameters untuk model BiLSTM dan 1.229.441 untuk model CNN, sementara `Lambda` tercatat memiliki nol parameter. Berdasarkan graph yang tersimpan, parameter BERT tidak terdaftar sebagai parameter model luar yang dilatih. Karena itu saya tidak menyebut run ini sebagai end-to-end BERT fine-tuning. Penggunaan `Lambda` juga membatasi portabilitas penyimpanan model; dokumentasi TensorFlow memperingatkan bahwa serialisasi `Lambda` bergantung pada Python bytecode dan sebaiknya tidak dipakai sebagai default untuk komponen kompleks [6].

## Training dan desain evaluasi

Training dijalankan selama 25 epoch dengan batch size 16. Split menggunakan `random_state=42` dan stratifikasi label. Tidak ada validation set yang terpisah: `test_dataset` diberikan sebagai `validation_data` pada setiap epoch dan dataset yang sama digunakan lagi untuk evaluasi akhir. Akibatnya test set bukan holdout independen. Kurva validation, perbandingan arsitektur, dan evaluasi akhir semuanya melihat set yang sama.

Masalah tersebut lebih berat karena test set hanya berisi dua contoh fraud. Satu perubahan prediksi pada kelas positif langsung mengubah recall sebesar 0,5. Nilai precision 1,0 juga hanya berasal dari satu prediksi positif yang benar tanpa false positive. Angka dengan dukungan sekecil ini tidak memiliki stabilitas yang cukup untuk menyatakan satu arsitektur unggul secara umum.

## Hasil run yang tersimpan

| Metric | BERT + BiLSTM | BERT + CNN |
|---|---:|---:|
| Binary cross-entropy loss | 0.3133 | 0.1205 |
| Accuracy | 0.9865 | 0.9865 |
| ROC AUC | 0.7361 | 0.5868 |
| Precision, fraud | 1.0000 | 1.0000 |
| Recall, fraud | 0.5000 | 0.5000 |
| Fraud F1-score | 0.6667 | 0.6667 |

Kedua model menghasilkan confusion matrix yang sama:

|  | Predicted non-fraud | Predicted fraud |
|---|---:|---:|
| Actual non-fraud | 72 | 0 |
| Actual fraud | 1 | 1 |

Accuracy dihitung sebagai

```math
A = \frac{TP+TN}{TP+TN+FP+FN}
```

Precision dan recall untuk kelas fraud adalah

```math
P = \frac{TP}{TP+FP}
```

```math
R = \frac{TP}{TP+FN}
```

sedangkan F1-score adalah

```math
F1 = 2\frac{PR}{P+R}
```

Dengan $TP=1$, $FP=0$, dan $FN=1$, kedua model memperoleh $P=1$, $R=0.5$, dan $F1=0.6667$. Accuracy 0,9865 terlihat tinggi karena 72 dari 74 observasi test adalah non-fraud. Sebagai pembanding minimum, classifier yang selalu memprediksi non-fraud akan mencapai

```math
A_{base} = \frac{72}{74} = 0.9730
```

Jadi kenaikan accuracy terhadap majority baseline pada test set ini hanya satu observasi, sekitar 1,35 percentage points. Pada data yang sangat imbalanced, accuracy dapat menutupi kegagalan pada kelas minoritas; precision-recall analysis lebih informatif untuk menilai kualitas prediksi positif [5].

ROC AUC berbeda walaupun confusion matrix kedua model sama karena AUC menggunakan ranking probabilitas pada berbagai threshold, bukan hanya keputusan pada threshold 0,5. Nilai BiLSTM lebih tinggi pada run ini, sementara CNN memiliki loss lebih rendah. Perbedaan tersebut tidak cukup untuk memilih model final karena test set dipakai selama training sebagai validation set, hanya ada dua contoh fraud di test set, dan tidak ada repeated evaluation atau interval uncertainty.

## Apa yang dapat disimpulkan

Run yang tersimpan membuktikan bahwa pipeline berhasil mengeksekusi tokenisasi BERT, membangun dua classifier head, menghitung class weights, menjalankan training, dan menghasilkan probabilitas serta metric. Pada threshold 0,5, kedua model membuat keputusan kelas yang identik pada 74 observasi test. CNN mencatat loss lebih rendah, sedangkan BiLSTM mencatat ROC AUC lebih tinggi.

Run ini tidak membuktikan bahwa model memiliki accuracy 98,65% pada distribusi EMSCAD yang sebenarnya. Ia juga tidak membuktikan CNN lebih baik daripada BiLSTM, BiLSTM lebih baik daripada CNN, atau BERT-based model lebih baik daripada baseline sederhana. Kegagalan parsing terjadi sebelum split dan training, test set tidak independen, serta jumlah fraud terlalu kecil. Menggunakan angka tersebut sebagai headline portfolio tanpa menyatakan keterbatasannya akan melebihkan bukti yang tersedia.

## Eksperimen berikutnya

Perbaikan pertama bukan tuning model. Data harus dibaca dengan parser yang mempertahankan struktur record, lalu jumlah baris, skema kolom, label, missing values, dan duplicates harus diperiksa sebelum preprocessing. Jika file lokal memang EMSCAD, statistik dasarnya harus dapat direkonsiliasi dengan sumber dataset atau perbedaan versinya harus dijelaskan [1]. Duplicate job ads perlu ditangani sebelum split agar iklan yang sama atau nyaris sama tidak bocor ke beberapa subset.

Setelah integritas data dipastikan, data perlu dibagi menjadi training, validation, dan test yang terpisah. Validation set dipakai untuk pemilihan model, epoch, hyperparameter, dan threshold; test set hanya dibuka sekali setelah keputusan model selesai. Majority-class baseline belum cukup sebagai satu-satunya pembanding. TF-IDF dengan logistic regression atau linear classifier layak diuji sebagai baseline teks sederhana sebelum menyimpulkan bahwa kompleksitas BERT, BiLSTM, atau CNN memberi keuntungan empiris.

Untuk imbalance, evaluasi sebaiknya berpusat pada confusion matrix, recall fraud, precision fraud, F1, dan precision-recall curve atau PR AUC, dengan ROC AUC sebagai informasi tambahan [5]. Threshold 0,5 tidak boleh dianggap optimal tanpa fungsi biaya atau analisis validation set. Jika false negative lebih mahal daripada false positive, threshold perlu dipilih berdasarkan trade-off tersebut, bukan berdasarkan default library.

Implementasi BERT juga perlu dibuat eksplisit: BERT harus benar-benar menjadi tracked layer di model, kemudian diputuskan apakah weights dibekukan atau di-fine-tune. Keputusan itu harus terlihat pada parameter model dan dapat diuji saat save-load. Setelah pipeline valid, model comparison baru layak dilakukan pada split yang sama dengan seed yang dikendalikan, dan uncertainty sebaiknya dilaporkan bila ukuran sampel positif masih terbatas.

## Reproducibility

Notebook utama berada di `notebooks/job-fraud-bert-bilstm-cnn.ipynb`. Direct dependencies yang dapat ditelusuri dari import notebook dicatat dalam `requirements.txt`, tetapi versi package asli tidak tersimpan dalam notebook. Repository ini karena itu belum reproducible secara ketat. Random state hanya ditetapkan pada `train_test_split`; seed NumPy dan TensorFlow tidak ditetapkan, sehingga run training stochastic tidak dijamin menghasilkan angka identik.

Dataset tidak disertakan. Notebook mengharapkan file `DataSet.csv` tersedia di working directory. Model `.keras`, processed CSV, notebook checkpoints, virtual environment, dan generated training plots tidak diperlakukan sebagai source files repository. Model yang tersimpan dari implementasi `Lambda` juga tidak saya anggap sebagai artifact deployment yang tervalidasi sebelum save-load behavior diuji secara eksplisit.

## Repository structure

```text
fraudulent-job-posting-bert-bilstm-cnn/
├── notebooks/
│   └── job-fraud-bert-bilstm-cnn.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

Struktur sengaja kecil. Tidak ada `src/`, `models/`, `data/processed/`, `tests/`, atau `reports/` karena project yang tersedia belum memiliki komponen terpisah yang membutuhkan folder tersebut. Menambah folder kosong tidak membuat eksperimen lebih reproducible.

## References

[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, “Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset,” *Future Internet*, vol. 9, no. 1, art. no. 6, 2017, doi: 10.3390/fi9010006. [Online]. Available: https://doi.org/10.3390/fi9010006

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” in *Proc. 2019 Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, Minneapolis, MN, USA, 2019, pp. 4171–4186, doi: 10.18653/v1/N19-1423. [Online]. Available: https://aclanthology.org/N19-1423/

[3] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735. [Online]. Available: https://doi.org/10.1162/neco.1997.9.8.1735

[4] Y. Kim, “Convolutional Neural Networks for Sentence Classification,” in *Proc. 2014 Conf. Empirical Methods in Natural Language Processing*, Doha, Qatar, 2014, pp. 1746–1751, doi: 10.3115/v1/D14-1181. [Online]. Available: https://aclanthology.org/D14-1181/

[5] T. Saito and M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” *PLOS ONE*, vol. 10, no. 3, e0118432, 2015, doi: 10.1371/journal.pone.0118432. [Online]. Available: https://doi.org/10.1371/journal.pone.0118432

[6] TensorFlow, “tf.keras.layers.Lambda,” *TensorFlow API Documentation*. [Online]. Available: https://www.tensorflow.org/api_docs/python/tf/keras/layers/Lambda. [Accessed: Sep. 8, 2026].
