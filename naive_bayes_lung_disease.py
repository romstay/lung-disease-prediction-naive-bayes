import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# ================================
# 1. Load Dataset
# ================================
data = pd.read_csv("data/predic_tabel.csv")

print("Jumlah data:", data.shape)
print(data.head())

# ================================
# 2. Encoding Data Kategorikal
# ================================
label_encoder = LabelEncoder()

for column in data.columns:
    data[column] = label_encoder.fit_transform(data[column])

# ================================
# 3. Pisahkan Fitur dan Label
# ================================
X = data.drop("Hasil", axis=1)
y = data["Hasil"]

# ================================
# 4. Split Data (80% Train - 20% Test)
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ================================
# 5. Model Naive Bayes
# ================================
model = GaussianNB()
model.fit(X_train, y_train)

# ================================
# 6. Prediksi
# ================================
y_pred = model.predict(X_test)

# ================================
# 7. Evaluasi
# ================================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n=== HASIL EVALUASI MODEL ===")
print(f"Akurasi   : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)
