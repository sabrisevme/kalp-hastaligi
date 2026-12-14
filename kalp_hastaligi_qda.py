"""Kalp Hastalığı Tahmini - QDA (Quadratic Discriminant Analysis)

Veri seti: https://www.kaggle.com/datasets/oktayrdeki/heart-disease
"""
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Parametreler
parametreler = {
    "test_size": 0.2,      # verinin %20'si test için
    "random_state": 42,    # her çalıştırmada aynı sonuç
    "priors": [0.5, 0.5],  # iki sınıfa eşit önem (hasta sayısı az olduğu için)
    "reg_param": 0.5,      # aşırı öğrenmeyi azaltır
}

# 1. Veriyi oku
veri = pd.read_csv("heart_disease.csv")

# 2. Yazı olan değerleri sayıya çevir
veri = veri.replace({"No": 0, "Yes": 1,
                     "Female": 0, "Male": 1,
                     "Low": 0, "Medium": 1, "High": 2})

# 3. Girdi (X) ve hedef (y)
X = veri.drop(columns="Heart Disease Status")
y = veri["Heart Disease Status"].astype(int)

# 4. Eğitim ve test olarak ayır
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=parametreler["test_size"],
    random_state=parametreler["random_state"],
    stratify=y,  # hasta oranı iki tarafta da aynı kalsın
)

# 5. Eksik değerleri eğitim verisinin ortanca değeriyle doldur
ortanca = X_train.median()
X_train = X_train.fillna(ortanca)
X_test = X_test.fillna(ortanca)

# 6. Ölçeklendir (tüm sütunlar benzer aralığa gelsin)
olcekleyici = StandardScaler()
X_train = olcekleyici.fit_transform(X_train)
X_test = olcekleyici.transform(X_test)

# 7. Modeli eğit
model = QuadraticDiscriminantAnalysis(
    priors=parametreler["priors"],
    reg_param=parametreler["reg_param"],
)
model.fit(X_train, y_train)

# 8. Tahmin yap ve skorları hesapla
y_pred = model.predict(X_test)

skorlar = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1 Score": f1_score(y_test, y_pred),
}

for ad, deger in skorlar.items():
    print(f"{ad}: {deger:.4f}")
