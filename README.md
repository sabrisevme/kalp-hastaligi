# Kalp Hastalığı Sınıflandırması (QDA)

[Kaggle heart-disease](https://www.kaggle.com/datasets/oktayrdeki/heart-disease) veri setiyle (10.000 kayıt, 20 özellik) Quadratic Discriminant Analysis eğitimi.

## Çalıştırma
```
pip install -r requirements.txt
python kalp_hastaligi_qda.py
```

## Sonuç
```
Accuracy: 0.5095
Precision: 0.1983
Recall: 0.4775
F1 Score: 0.2803
```

## Yorum
Sınıflar dengesiz (%80 No, %20 Yes). Herkese "No" diyen bir model %80 accuracy alır ama hiç hastayı bulamaz.
Bu yüzden sınıf öncülleri eşitlendi (`priors=[0.5, 0.5]`); accuracy düşer, recall yükselir.
Skorların düşük olması, veri setindeki özelliklerin hedefle neredeyse ilişkisiz olduğunu düşündürüyor.
