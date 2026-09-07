import pandas as pd
import numpy as np
import re
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import plot_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from google.colab import drive
from bs4 import BeautifulSoup
import time
import os
from tqdm import tqdm
from transformers import BertTokenizer, TFBertModel
from imblearn.over_sampling import SMOTE
import gc
import warnings
warnings.filterwarnings('ignore')

# Mount Google Drive
drive.mount('/content/drive')

# Set path ke file dataset
file_path = "G:/My Drive/DataSet.csv"

# 1. Load data
print("Loading dataset...")
df = pd.read_csv(file_path)
print(f"Dataset shape: {df.shape}")

# 2. Eksplorasi Data
print("\nMelihat distribusi kelas target:")
print(df['fraudulent'].value_counts())
print(f"Persentase iklan palsu: {df['fraudulent'].mean()*100:.2f}%")

# Melihat kolom apa saja yang tersedia
print("\nKolom dalam dataset:")
print(df.columns.tolist())

# Melihat missing values pada kolom teks
text_columns = ['title', 'location', 'department', 'company_profile', 'description', 'requirements', 'benefits']
print("\nMissing values pada kolom teks:")
print(df[text_columns].isnull().sum())

# 3. Praproses Data
print("\nMempraproses data...")

# Fungsi untuk membersihkan teks dari HTML dan karakter khusus
def clean_text(text):
    if isinstance(text, str):
        # Hapus HTML tags
        text = BeautifulSoup(text, "html.parser").get_text()
        # Hapus karakter khusus dan angka
        text = re.sub(r'[^\w\s]', ' ', text)
        # Hapus whitespace berlebih
        text = re.sub(r'\s+', ' ', text).strip().lower()
        return text
    return ""

# Mengisi nilai yang hilang dan menggabungkan kolom teks
for col in text_columns:
    df[col] = df[col].fillna("").apply(clean_text)

# Gabungkan semua kolom teks menjadi satu kolom
df['text'] = df['title'] + " " + df['location'] + " " + df['department'] + " " + \
             df['company_profile'] + " " + df['description'] + " " + \
             df['requirements'] + " " + df['benefits']

print(f"Contoh teks setelah praproses:\n{df['text'].iloc[0][:300]}...")

# 4. Persiapan Data untuk BERT
print("\nMempersiapkan data untuk BERT...")

# Ambil fitur dan target
X = df['text'].values
y = df['fraudulent'].values

# Split data menjadi training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train set shape: {X_train.shape}, {y_train.shape}")
print(f"Test set shape: {X_test.shape}, {y_test.shape}")

# 5. Load BERT Tokenizer dan Model
print("\nLoading BERT model dan tokenizer...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = TFBertModel.from_pretrained('bert-base-uncased')

# 6. Fungsi untuk encoding teks dengan BERT
def encode_texts(texts, max_length=128):
    """
    Encode teks dengan BERT tokenizer
    """
    input_ids = []
    attention_masks = []
    
    for text in tqdm(texts):
        # Batasi panjang teks untuk efisiensi
        text = text[:10000]  # Batasi panjang teks untuk menghindari OOM
        
        encoded = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='tf'
        )
        
        input_ids.append(encoded['input_ids'])
        attention_masks.append(encoded['attention_mask'])
    
    # Convert lists to tensors
    input_ids = tf.concat(input_ids, axis=0)
    attention_masks = tf.concat(attention_masks, axis=0)
    
    return input_ids, attention_masks

# 7. Memproses data dengan BERT dalam batch untuk menghindari OOM
print("\nEncoding teks dengan BERT...")

def process_in_batches(texts, batch_size=64, max_length=128):
    all_input_ids = []
    all_attention_masks = []
    all_embeddings = []
    
    # Proses data dalam batch
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i+batch_size]
        batch_input_ids, batch_attention_masks = encode_texts(batch_texts, max_length)
        
        # Ambil embedding dari BERT
        outputs = bert_model([batch_input_ids, batch_attention_masks])
        embeddings = outputs[0]  # [batch_size, seq_length, hidden_size]
        
        # Ekstrak embedding CLS token (representasi keseluruhan kalimat)
        cls_embeddings = embeddings[:, 0, :]  # [batch_size, hidden_size]
        
        all_input_ids.append(batch_input_ids)
        all_attention_masks.append(batch_attention_masks)
        all_embeddings.append(cls_embeddings)
        
        # Clear memory
        tf.keras.backend.clear_session()
        gc.collect()
    
    # Combine all batches
    return np.vstack(all_embeddings)

# Proses data train dan test
print("Processing train data...")
train_embeddings = process_in_batches(X_train)
print("Processing test data...")
test_embeddings = process_in_batches(X_test)

print(f"Train embeddings shape: {train_embeddings.shape}")
print(f"Test embeddings shape: {test_embeddings.shape}")

# 8. Handle Class Imbalance dengan SMOTE
print("\nMengatasi ketidakseimbangan kelas dengan SMOTE...")
smote = SMOTE(random_state=42)
train_embeddings_resampled, y_train_resampled = smote.fit_resample(train_embeddings, y_train)

print(f"Distribusi kelas setelah SMOTE: {np.bincount(y_train_resampled)}")
print(f"Train embeddings shape setelah SMOTE: {train_embeddings_resampled.shape}")

# 9. Reshape embeddings untuk input ke LSTM
# Untuk LSTM, kita perlu reshape data menjadi 3D: [samples, time_steps, features]
# BERT CLS embeddings sudah dalam bentuk 2D: [samples, features]
# Kita akan menambahkan time_steps=1
train_embeddings_lstm = np.expand_dims(train_embeddings_resampled, axis=1)
test_embeddings_lstm = np.expand_dims(test_embeddings, axis=1)

print(f"Train embeddings shape for LSTM: {train_embeddings_lstm.shape}")
print(f"Test embeddings shape for LSTM: {test_embeddings_lstm.shape}")

# 10. Membangun model BERT+LSTM
print("\nMembangun model BERT+LSTM...")

def build_model(input_shape):
    # Input layer
    inputs = Input(shape=input_shape)
    
    # LSTM layers
    x = Bidirectional(LSTM(128, return_sequences=True))(inputs)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(64))(x)
    x = Dropout(0.3)(x)
    
    # Dense layers
    x = Dense(32, activation='relu')(x)
    x = Dropout(0.2)(x)
    
    # Output layer
    outputs = Dense(1, activation='sigmoid')(x)
    
    # Build and compile model
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model

# Buat model
input_shape = train_embeddings_lstm.shape[1:]
model = build_model(input_shape)
model.summary()

# 11. Setup callbacks
checkpoint_path = "bert_lstm_model.h5"
callbacks = [
    EarlyStopping(monitor='val_auc', patience=3, mode='max', restore_best_weights=True),
    ModelCheckpoint(checkpoint_path, monitor='val_auc', mode='max', save_best_only=True, verbose=1)
]

# 12. Train model
print("\nTraining model...")
history = model.fit(
    train_embeddings_lstm,
    y_train_resampled,
    epochs=10,
    batch_size=32,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1
)

# 13. Evaluasi model
print("\nEvaluasi model...")
y_pred_proba = model.predict(test_embeddings_lstm)
y_pred = (y_pred_proba > 0.5).astype(int)

# Tampilkan classification report
print("\nClassification Report:")
report = classification_report(y_test, y_pred)
print(report)

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 14. Visualisasi hasil
print("\nVisualisasi hasil...")

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png')
plt.show()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
plt.axhline(y=np.sum(y_test)/len(y_test), color='red', linestyle='--', label='Baseline')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc="lower left")
plt.savefig('pr_curve.png')
plt.show()

# Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Legitimate', 'Fraudulent'],
            yticklabels=['Legitimate', 'Fraudulent'])
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.show()

# 15. Simpan model
print("\nMenyimpan model ke Google Drive...")
model.save('/content/drive/MyDrive/bert_lstm_job_fraud_model')
print("Model telah disimpan di Google Drive")

# 16. Fungsi untuk prediksi iklan baru
def predict_job_ad(text, model, max_length=128):
    # Bersihkan teks
    clean = clean_text(text)
    
    # Encode dengan BERT
    input_ids, attention_masks = encode_texts([clean], max_length)
    
    # Ambil embedding
    outputs = bert_model([input_ids, attention_masks])
    embeddings = outputs[0]
    cls_embeddings = embeddings[:, 0, :]
    
    # Reshape untuk LSTM
    embeddings_lstm = np.expand_dims(cls_embeddings, axis=1)
    
    # Prediksi
    prediction = model.predict(embeddings_lstm)[0][0]
    
    return {
        'probability': float(prediction),
        'prediction': 'Fraudulent' if prediction > 0.5 else 'Legitimate',
        'confidence': float(max(prediction, 1-prediction))
    }

# Contoh penggunaan fungsi prediksi
print("\nContoh prediksi untuk iklan baru:")
sample_ad = """Marketing Intern, US, NY, New York, Marketing, We're Food52, and we've created a groundbreaking and award-winning cooking site. We support, connect, and celebrate home cooks, and give them everything they need in one place. Food52, a fast-growing, James Beard Award-winning online food community and crowd-sourced and curated recipe hub, is currently interviewing full- and part-time unpaid interns to work in a small team of editors, executives, and developers in its New York City headquarters."""

result = predict_job_ad(sample_ad, model)
print(f"Prediksi: {result['prediction']}")
print(f"Probabilitas: {result['probability']:.4f}")
print(f"Confidence: {result['confidence']:.4f}")

print("\nSelesai!")
