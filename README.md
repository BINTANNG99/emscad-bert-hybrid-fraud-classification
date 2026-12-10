# EMSCAD Fraudulent Job Posting Classification with BERT Hybrids

Saya mengerjakan klasifikasi biner lowongan kerja menjadi `legitimate` dan `fraudulent` pada Employment Scam Aegean Dataset (EMSCAD). Eksperimen yang saya pertahankan berfokus pada representasi `bert-base-uncased` yang diteruskan ke LSTM, CNN, atau gabungan LSTM-CNN, lalu diuji dengan beberapa cara menangani ketidakseimbangan kelas. Saya juga membuat eksperimen multimodal yang memisahkan teks, fitur kategorikal, dan fitur numerik. Tujuan repository ini bukan mengklaim satu arsitektur sebagai model terbaik, karena hasil eksekusi yang tersimpan belum cukup bersih untuk mendukung klaim tersebut.

## Data dan target

Paper asal EMSCAD mencatat 17.880 iklan pekerjaan dari Workable yang dipublikasikan pada 2012–2014. Sebanyak 17.014 diberi label legitimate dan 866 diberi label fraudulent melalui anotasi manual oleh staf Workable [1]. Angka yang terbaca pada notebook saya sama: 17.014 kelas `f` dan 866 kelas `t`, sehingga proporsi fraud hanya sekitar 4,84%.

| Kelas | Jumlah | Proporsi |
| --- | ---: | ---: |
| Legitimate | 17.014 | 95,16% |
| Fraudulent | 866 | 4,84% |
| Total | 17.880 | 100% |

Ketimpangan ini membuat accuracy mudah memberi kesan yang salah. Jika seluruh 17.880 observasi ditebak sebagai legitimate, accuracy aritmetisnya sudah:

```math
A_0 = \frac{17014}{17880} = 0.9516
```

Nilai 95,16% tersebut bukan hasil model, melainkan baseline mayoritas yang dihitung langsung dari distribusi kelas. TensorFlow juga memperingatkan bahwa accuracy dapat tidak informatif pada klasifikasi yang sangat imbalanced dan menyarankan melihat metrik yang memisahkan kesalahan kelas positif dan negatif [4].

EDA awal saya mencatat 235 baris duplikat identik pada 18 kolom. Pada beberapa eksperimen text-only, `drop_duplicates()` dijalankan sebelum pemisahan data dan menyisakan 17.645 observasi. Perlakuan duplikat tidak konsisten di seluruh notebook: eksperimen multimodal memakai 17.880 baris dan tidak menjalankan deduplikasi yang sama. Karena itu, angka antar-notebook tidak boleh dibandingkan seolah berasal dari dataset yang identik.

## Representasi teks dan model

Saya menggunakan checkpoint `bert-base-uncased`. BERT mempelajari representasi bidirectional dengan memperhitungkan konteks kiri dan kanan pada setiap lapisan [2], sedangkan model card checkpoint yang dipakai menjelaskan bahwa model tersebut dipretrain pada teks bahasa Inggris dan tidak membedakan huruf besar dan kecil [3]. Pada eksperimen text-only, beberapa kolom seperti `title`, `company_profile`, `description`, `requirements`, dan `benefits` dibersihkan lalu digabung sebelum tokenisasi BERT.

Di atas representasi BERT, saya menguji tiga kepala klasifikasi: BERT+LSTM, BERT+CNN, dan BERT+LSTM+CNN. Eksperimen yang berbeda tidak selalu memakai konfigurasi BERT yang sama. Ada notebook yang membekukan BERT, ada yang membuatnya trainable, panjang input berubah antara 256 dan 512 token, ukuran batch berubah, dan jumlah epoch juga berbeda. Karena variabel eksperimennya berubah bersamaan, perbedaan hasil antar-notebook tidak dapat diatribusikan hanya kepada LSTM, CNN, resampling, atau split ratio.

Keluaran akhir memakai sigmoid untuk menghasilkan probabilitas kelas fraud. Loss yang dipakai adalah binary cross-entropy, sesuai fungsi loss biner pada TensorFlow [5]:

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

Di sini $N$ adalah jumlah observasi, $y_i$ adalah label biner observasi ke-$i$, dan $p_i$ adalah probabilitas fraud yang diprediksi model. Nilai loss mengecil ketika probabilitas yang diberikan kepada label aktual membesar.

## Eksperimen imbalance dan validasi

Saya mencoba tiga arah utama. Eksperimen imbalanced mempertahankan distribusi kelas dan memberi bobot lebih besar pada kelas fraud. Eksperimen balanced tanpa cross-validation melakukan random undersampling hanya pada data training sampai kedua kelas berisi 600 observasi. Eksperimen balanced dengan cross-validation melakukan random oversampling pada training fold, bukan validation fold.

Untuk class weighting, implementasi menggunakan bentuk:

```math
w_c = \frac{N}{2N_c}
```

dengan $N$ sebagai jumlah observasi training dan $N_c$ sebagai jumlah observasi kelas $c$. Pada data imbalanced, bobot fraud menjadi jauh lebih besar karena kelas tersebut jauh lebih sedikit. Class weighting tidak mengubah jumlah observasi, sedangkan undersampling membuang sebagian kelas mayoritas dan oversampling menggandakan observasi kelas minoritas. Ketiganya menjawab masalah yang sama dengan konsekuensi data yang berbeda, sehingga hasilnya harus dibandingkan pada split, fitur, dan prosedur evaluasi yang sama sebelum saya memilih salah satunya.

Desain yang paling mendekati evaluasi final pada arsip adalah eksperimen 70/15/15: sekitar 70% data menjadi training overall untuk 2-fold stratified cross-validation, 15% menjadi fixed validation, dan 15% disimpan sebagai final test. `StratifiedKFold` mempertahankan proporsi kelas pada setiap fold sedekat mungkin dengan distribusi target [6]. Pada output yang tersimpan, training overall berisi 12.330 observasi, fixed validation 2.643, dan final test 2.643. Eksekusinya berhenti pada fold pertama, sehingga tidak ada hasil final test yang sah untuk dilaporkan.

## Kesalahan yang saya temukan pada eksperimen lama

Pada beberapa notebook text-only, saya memasukkan kolom `in_balanced_dataset` ke `combined_text`. Itu keputusan yang salah untuk evaluasi prediktif. Target sebenarnya adalah `fraudulent`, sedangkan `in_balanced_dataset` merupakan kolom terpisah dari isi iklan dan nama kolomnya berkaitan dengan konstruksi subset dataset. Saya tidak menemukan dokumentasi primer yang cukup untuk memastikan bagaimana kolom tersebut dibentuk, sehingga saya tidak akan mengarang hubungan pastinya dengan target. Tetap saja, memasukkan metadata konstruksi dataset sebagai fitur membuka risiko model mempelajari artefak dataset, bukan ciri lowongan yang tersedia pada kasus baru.

Eksperimen multimodal memperbaiki bagian itu dengan membuang `fraudulent` dan `in_balanced_dataset` dari fitur. Teks diproses sebagai input BERT, fitur numerik diskalakan dengan `StandardScaler` di dalam fold, dan fitur kategorikal dipetakan ke indeks. Ada kelemahan lain: vocabulary atau mapping kategori dibentuk dari seluruh dataset sebelum cross-validation. Proses itu tidak memakai label target, jadi bukan target leakage, tetapi validation fold tetap ikut menentukan ruang kategori yang diketahui pipeline. Untuk evaluasi yang benar-benar training-fold-only, mapping tersebut seharusnya dibentuk dari training fold dan menyediakan kode khusus untuk kategori yang belum pernah dilihat.

Deduplikasi juga belum konsisten. Eksperimen multimodal memakai seluruh 17.880 baris, sedangkan EDA sebelumnya menemukan 235 duplikat identik. Dengan shuffled cross-validation, baris identik dapat saja jatuh ke fold berbeda. Saya belum menghitung overlap aktual antar-fold, jadi saya tidak menyatakan leakage itu pasti terjadi; risikonya belum diuji dan harus diselesaikan sebelum angka cross-validation dipakai sebagai estimasi generalisasi.

## Mengapa hasil lama tidak saya jadikan hasil final

Eksperimen awal dengan split 70/30 menyimpan output `Testing batches: 336`, yang konsisten dengan test set sekitar 5.364 observasi pada batch size 16. Akan tetapi, classification report yang tersimpan kemudian hanya memiliki support 74. Output itu berasal dari state eksekusi yang tidak konsisten dengan source code yang tersimpan. Pada workflow yang sama, test set juga dipakai sebagai `validation_data` selama training dan dipakai lagi untuk evaluasi akhir. Test set tersebut tidak lagi untouched.

Output lama mencatat accuracy 0,9865 dengan recall fraud 0,50, tetapi classification report-nya hanya berisi dua observasi fraud. Saya tidak memakai angka itu sebagai performa final. Selain konflik ukuran sampel, accuracy tersebut juga harus dibaca terhadap baseline mayoritas 0,9516 dan bersama precision, recall, F1, serta AUC. Precision dan recall untuk kelas fraud adalah:

```math
P = \frac{TP}{TP+FP}
```

```math
R = \frac{TP}{TP+FN}
```

dan F1 adalah:

```math
F1 = 2\frac{PR}{P+R}
```

$TP$ adalah fraud yang diprediksi fraud, $FP$ adalah legitimate yang salah ditandai fraud, dan $FN$ adalah fraud yang terlewat. Precision menjawab seberapa banyak prediksi fraud yang benar, sedangkan recall menjawab seberapa banyak fraud aktual yang berhasil ditemukan [4]. Dalam task dengan 4,84% kelas positif, saya tidak menganggap accuracy tunggal cukup untuk memilih model.

Eksperimen balanced, imbalanced CV, dan multimodal yang lebih baru juga tidak menyimpan satu rangkaian hasil lengkap untuk seluruh model. Beberapa berhenti saat training fold pertama, sedangkan eksperimen multimodal baru berjalan sebagian pada model berikutnya. Karena bukti hasilnya tidak lengkap dan beberapa workflow memiliki risiko fitur proxy atau preprocessing lintas fold, repository ini belum memiliki model yang dapat disebut **best model** atau satu angka performa final yang dapat dipertanggungjawabkan.

## Batas klaim dan perbaikan yang diperlukan

Yang dapat saya dokumentasikan dari project ini adalah desain eksperimen, distribusi data, preprocessing yang benar-benar ada di source, arsitektur yang diuji, serta kegagalan evaluasi yang ditemukan. Saya belum memiliki dasar untuk mengatakan BERT+LSTM, BERT+CNN, atau BERT+LSTM+CNN lebih unggul. Saya juga belum memiliki eksperimen terkontrol yang memisahkan pengaruh arsitektur, resampling, fine-tuning BERT, panjang input, dan split ratio.

Sebelum menghasilkan tabel model comparison baru, saya perlu menghapus `in_balanced_dataset` dari seluruh input, melakukan deduplikasi sebelum split, dan memastikan semua preprocessing yang belajar dari data hanya di-fit pada training fold. Satu final test set harus disimpan dan tidak dipakai untuk early stopping, tuning, pemilihan model, atau keputusan preprocessing. Ketiga arsitektur kemudian harus dibandingkan pada data split dan preprocessing yang sama, disertai baseline sederhana. Untuk class imbalance ini, accuracy tetap boleh dilaporkan, tetapi keputusan model harus mempertimbangkan sekurang-kurangnya precision, recall, F1, ROC-AUC atau PR-AUC, serta confusion matrix sesuai biaya false positive dan false negative yang ingin dinilai [4].

## Reproducibility

Archive project berisi notebook, tetapi tidak menyertakan `DataSet.csv`. Notebook mengharapkan file tersebut tersedia di lingkungan runtime, umumnya melalui path Colab `/content/DataSet.csv`. Karena dataset tidak ikut dalam repository dan sebagian run berhenti sebelum selesai, clone repository saja belum cukup untuk mereproduksi seluruh hasil lama.

Dependency Python yang terlihat dari source dicantumkan di `requirements.txt`. Versi package asli tidak dapat direkonstruksi dengan pasti dari source notebook, sehingga saya tidak mengunci versi yang tidak dapat saya verifikasi. Model BERT juga harus diunduh saat runtime melalui Transformers.

## References

[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, “Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset,” *Future Internet*, vol. 9, no. 1, Art. no. 6, Mar. 2017, doi: 10.3390/fi9010006. [Online]. Available: https://doi.org/10.3390/fi9010006

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” in *Proc. 2019 Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, Minneapolis, MN, USA, 2019, pp. 4171–4186, doi: 10.18653/v1/N19-1423. [Online]. Available: https://aclanthology.org/N19-1423/

[3] Hugging Face, “google-bert/bert-base-uncased.” [Online]. Available: https://huggingface.co/google-bert/bert-base-uncased. [Accessed: Sep. 8, 2026].

[4] TensorFlow, “Classification on imbalanced data.” [Online]. Available: https://www.tensorflow.org/tutorials/structured_data/imbalanced_data. [Accessed: Sep. 8, 2026].

[5] TensorFlow, “tf.keras.losses.BinaryCrossentropy.” [Online]. Available: https://www.tensorflow.org/api_docs/python/tf/keras/losses/BinaryCrossentropy. [Accessed: Sep. 8, 2026].

[6] Scikit-learn, “StratifiedKFold.” [Online]. Available: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html. [Accessed: Sep. 8, 2026].

## Merged experiments

Related experiments from earlier repositories were consolidated here. Each is preserved with its full commit history on its own branch:

- [`merged/fake-job-posting-detection-bert`](https://github.com/BINTANNG99/emscad-bert-hybrid-fraud-classification/tree/merged/fake-job-posting-detection-bert), formerly `BINTANNG99/fake-job-posting-detection-bert`
- [`merged/fraudulent-job-posting-bert-bilstm-cnn`](https://github.com/BINTANNG99/emscad-bert-hybrid-fraud-classification/tree/merged/fraudulent-job-posting-bert-bilstm-cnn), formerly `BINTANNG99/fraudulent-job-posting-bert-bilstm-cnn`
- [`merged/job-fraud-bert-bilstm-experiments`](https://github.com/BINTANNG99/emscad-bert-hybrid-fraud-classification/tree/merged/job-fraud-bert-bilstm-experiments), formerly `BINTANNG99/job-fraud-bert-bilstm-experiments`
