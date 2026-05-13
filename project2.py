import pandas as pd
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Baca dataset
data = pd.read_csv('project2/data/student_scores.csv')
print(data.head())

# Visualisasi data
plt.scatter(data["jam_belajar"], data["nilai_akhir"])
plt.xlabel("Jam Belajar")
plt.ylabel("Nilai Akhir")
plt.title("Hubungan Jam Belajar dan Nilai Akhir")
plt.show()

# Pisahkan fitur dan target
x = data[["jam_belajar", "kehadiran", "tugas_selesai"]]
y = data["nilai_akhir"]

# Split data menjadi training dan testing
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
    )

# Train model
model = LinearRegression()
model.fit(x_train, y_train)

# Tampilkan data testing
print("Data Testing:")
print("Fitur:")
print(x_test)
print("Target:")
print(y_test)

# Prediksi
prediksi = model.predict(x_test)
print("Prediksi:", prediksi)

# Evaluasi model
error = mean_absolute_error(y_test, prediksi)
print("Mean Absolute Error:", error)

# Prediksi manual 
hasil = model.predict([
    [5, 90, 10],
    [2, 80, 8],
    [8, 95, 12]
                       ])

for i, nilai in enumerate(hasil):
    print(f"Prediksi nilai akhir untuk data ke-{i+1}: {nilai:.2f}")

# Simpan model menggunakan pickle
import pickle

with open("../model/model.pkl", "wb") as file:
    pickle.dump(model, file)