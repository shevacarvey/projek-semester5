import joblib
from latih_dari_folder import fitur_gambar

paket = joblib.load("model_svm_resi.pkl")
model, kelas = paket["model"], paket["kelas"]

path = "image.png"
f = fitur_gambar(path).reshape(1, -1)
print("Prediksi:", model.predict(f)[0])
print("Probabilitas:", dict(zip(kelas, model.predict_proba(f)[0].round(4))))
