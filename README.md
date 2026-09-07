# Fraudulent Job Posting Detection with Frozen BERT Representations

This repository contains an exploratory binary text-classification experiment for distinguishing fraudulent and legitimate job advertisements. I combined multiple posting fields into one text representation, split the data into training, validation, and test sets, randomly undersampled only the training majority class, tokenized the text with BERT, and defined three neural heads: bidirectional LSTM, convolutional, and a combined LSTM-CNN architecture. The notebook is an experiment in progress, not a completed benchmark. Its saved execution does not contain test-set results for any model and does not contain a completed comparison among the three architectures, so there is no evidence in this repository for a "best model" claim.

## Dataset evidence and what can be verified

The loaded table contains 17,880 observations and 18 columns. The target contains 17,014 legitimate postings and 866 fraudulent postings, which is a fraudulent prevalence of about 4.84%. Those counts and the observed column schema match the Employment Scam Aegean Dataset described by Vidros et al. [1]. However, the notebook only loads a local file named `DataSet.csv`; it does not store a source URL, checksum, license record, or other provenance metadata. I therefore treat the data as consistent with EMSCAD rather than claiming that the repository independently proves the exact origin of that local file.

The class imbalance is large enough that accuracy requires a baseline. Before duplicate removal, a classifier that predicts every posting as legitimate would obtain

```math
A_{maj} = \frac{17014}{17880} \approx 0.9516
```

without identifying a single fraudulent posting. After the recorded stratified split, the test set contains 2,518 legitimate and 129 fraudulent observations, so the corresponding all-legitimate test baseline is approximately 95.13%. Any later accuracy result should be interpreted against that baseline rather than described as strong in isolation.

## Preprocessing and the decisions that matter

Missing text fields are replaced with empty strings, selected binary fields are filled with `False`, exact duplicate rows are removed, HTML is converted to visible text, text is lowercased, punctuation is replaced by spaces, digits are removed, and whitespace is normalized. Duplicate removal reduces the dataset from 17,880 to 17,645 rows, so 235 exact duplicate rows are discarded. The notebook then concatenates the cleaned textual fields and several metadata fields into one `combined_text` value for each posting.

Several choices deserve more scrutiny before this pipeline is treated as a valid predictive system. First, the feature `in_balanced_dataset` is converted into text and appended to the model input. Its name indicates dataset-construction membership rather than information naturally available in a new job posting. The notebook does not audit its relationship with the target, so using it creates a material leakage risk and it should be excluded until that relationship is explicitly tested. This is a risk diagnosis, not a claim that leakage has already been numerically proven.

Second, punctuation and every digit are removed before BERT tokenization. That may discard salary amounts, years of experience, phone-like patterns, identifiers, or punctuation cues that could contain predictive information. The notebook does not run an ablation study, so there is no empirical basis for saying this cleaning improves BERT performance. BERT was designed as a pretrained bidirectional Transformer representation that can be adapted to downstream tasks [2]; preprocessing should therefore be justified against the pretrained tokenizer rather than added merely because it is common in older bag-of-words pipelines.

Third, the combined text is truncated to 512 BERT tokens. The notebook reports character lengths with a mean of about 2,714 and a maximum of 14,524 characters, but it never measures the number of tokens lost to truncation. Because fields are concatenated in a fixed order, later fields can be systematically omitted when earlier content consumes the token budget. The current experiment therefore cannot show which source fields actually reach the encoder for long postings.

## Split, undersampling, and information loss

The notebook uses stratified splitting to allocate approximately 70% of the deduplicated data to training, 15% to validation, and 15% to testing. The recorded counts are 12,351 training observations, 2,647 validation observations, and 2,647 test observations. Random undersampling is applied only to the training set, which avoids directly resampling the validation and test distributions. Random under-sampling works by randomly selecting a subset of the majority class [3].

The cost is substantial information loss. The original training set contains 11,751 legitimate and 600 fraudulent observations. Balancing it to 600 observations per class discards 11,151 legitimate training examples, or about 94.89% of the available majority-class training data. That may be an acceptable experimental trade-off for computational cost or class balance, but the notebook does not compare it with class weighting, threshold adjustment, different sampling ratios, or training on the original distribution. It therefore cannot establish that 1:1 undersampling is the appropriate choice for this dataset.

The notebook then calculates class weights after creating a perfectly balanced training set. Both weights become 1.0, so they add no effective reweighting. Keeping this step is computationally harmless but conceptually redundant and makes the pipeline look more sophisticated than it is.

## Model definitions and a serialization concern

The three candidate architectures use `bert-base-uncased` as the encoder and set the BERT component to non-trainable. The downstream alternatives are a bidirectional LSTM head, parallel one-dimensional CNN branches, and a combined LSTM-CNN head. The original BERT paper describes the pretrained bidirectional Transformer foundation used by this family of models [2], while the current Transformers documentation identifies the `bert-base-uncased` checkpoint and BERT interfaces [4].

In this notebook the BERT model is called from inside a Keras `Lambda` layer. The saved model summary for the LSTM variant reports only 951,553 parameters, which corresponds to the downstream head and does not expose BERT's parameters in the summary. Keras documents that `Lambda` layers are intended mainly for simple expressions or quick experimentation and have serialization limitations; subclassed or explicitly tracked layers are preferred when model saving and inspection matter [5]. Because the notebook later intends to save `.keras` models, this design should be validated with an actual save-and-reload test before claiming that the exported artifact is portable or self-contained.

## Metrics and what they would mean

For the fraudulent class $c=1$, precision is

```math
P_c = \frac{TP_c}{TP_c + FP_c}
```

and recall is

```math
R_c = \frac{TP_c}{TP_c + FN_c}
```

with F1-score

```math
F1_c = 2\frac{P_c R_c}{P_c + R_c}
```

where $TP_c$ is the number of fraudulent postings correctly identified, $FP_c$ is the number of legitimate postings incorrectly flagged as fraudulent, and $FN_c$ is the number of fraudulent postings missed. These metrics answer different questions from accuracy. For this imbalanced task, reporting the class distribution and the majority baseline is necessary so that a high accuracy value is not mistaken for useful fraud detection.

The model is optimized with binary cross-entropy. For $N$ observations, target $y_i \in \{0,1\}$, and predicted fraud probability $p_i$, the loss can be written as

```math
L = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log(p_i) + (1-y_i)\log(1-p_i)\right]
```

This objective trains probability estimates against the observed labels, but it does not by itself choose an operational decision threshold. The evaluation function uses a fixed 0.5 threshold. No threshold analysis is recorded, so 0.5 should be treated as a default used by the experiment, not an empirically optimized fraud-screening threshold.

## What the saved run actually contains

The notebook is configured for one epoch. The saved execution starts training the frozen-BERT LSTM variant and records training progress, but it does not contain the validation summary, test evaluation, confusion matrix, classification report, or return values expected after the training function completes. The CNN and LSTM-CNN training calls have no saved results, the comparison cell has no output, and the model-saving cell has no output. These facts make the current repository incomplete as a model-comparison study.

I therefore do not report the partial training accuracy, AUC, precision, or recall line as a final result. It is a transient training log from a balanced training set, not a held-out evaluation. Calling one architecture superior from this state would be unsupported.

## What needs to happen next

The first correction is to remove or independently audit `in_balanced_dataset` before any model is retrained. The second is to establish a transparent baseline on the untouched validation and test distributions, then compare the undersampled experiment against at least one reasonable alternative that retains more majority-class information. The third is to measure truncation rates and inspect which fields are lost at 512 tokens. Only after those validity checks should architecture tuning become a priority.

A complete next run should record all validation and test metrics, confusion matrices, threshold choice, random seed, dependency versions, and a successful save-and-reload check. If several architectures are compared, they must use the same split, preprocessing, tokenization, sampling rule, threshold-selection procedure, and evaluation metrics. Without those controls, differences in reported performance would not isolate model architecture.

## Reproducibility status

The exact `DataSet.csv` file is not included, and the notebook does not record its hash or acquisition URL. Exact package versions are also missing. The repository therefore documents the experiment and its saved outputs but is not fully reproducible from the files provided here. The `.gitignore` excludes CSV data, model artifacts, generated metric images, environment files, and notebook checkpoints so that unverified data or large generated artifacts are not accidentally committed.

## Repository structure

```text
fake-job-posting-detection-bert/
├── .gitignore
├── README.md
├── fake_job_posting_detection_bert.ipynb
└── requirements.txt
```

No `models/`, `data/`, `reports/`, or `src/` directories are created because the supplied project does not contain stable artifacts that justify those folders.

## References

[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, "Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset," Future Internet, vol. 9, no. 1, p. 6, Mar. 2017, doi: 10.3390/fi9010006. [Online]. Available: https://doi.org/10.3390/fi9010006

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in Proc. 2019 Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies, vol. 1, pp. 4171-4186, 2019, doi: 10.18653/v1/N19-1423. [Online]. Available: https://doi.org/10.18653/v1/N19-1423

[3] imbalanced-learn developers, "RandomUnderSampler," imbalanced-learn documentation, 2026. [Online]. Available: https://imbalanced-learn.org/stable/references/generated/imblearn.under_sampling.RandomUnderSampler.html. Accessed: Sep. 8, 2026.

[4] Hugging Face, "BERT," Transformers documentation. [Online]. Available: https://huggingface.co/docs/transformers/en/model_doc/bert. Accessed: Sep. 8, 2026.

[5] Keras, "Lambda layer," Keras API documentation. [Online]. Available: https://keras.io/api/layers/core_layers/lambda/. Accessed: Sep. 8, 2026.
