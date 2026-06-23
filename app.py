from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Memuat file model dan scaler yang berada di folder yang sama
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Pilihan model yang tersedia sesuai dengan dokumen
model_names = ['Decision Tree', 'SVC']

@app.route('/')
def index():
    # Menampilkan halaman utama index.html dengan membawa data pilihan model
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    # Mengambil input pilihan model dari form HTML
    selected_model = request.form['model']
    
    # Mengambil seluruh data input fitur medis dari form HTML
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'Blood Pressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'Diabetes PedigreeFunction': float(request.form['diabetes_pedigree']),
        'Age': int(request.form['age'])
    }
    
    # Mengubah data input menjadi DataFrame panda
    input_data = pd.DataFrame(data, index=[0])
    
    # Melakukan transformasi skala data menggunakan objek scaler yang sudah dimuat
    input_data_scaled = scaler.transform(input_data)
    
    # Menentukan indeks objek model yang dipilih oleh user
    selected_model_idx = model_names.index(selected_model)
    selected_model_obj = model[selected_model_idx]
    
    # Melakukan prediksi hasil berdasarkan data yang sudah diskala
    prediction = selected_model_obj.predict(input_data_scaled)
    
    # Menentukan label string berdasarkan nilai array prediksi
    if prediction[0] == 1:
        prediction_result = 'Diabetic'
    else:
        prediction_result = 'Non-Diabetic'
        
    # Mengembalikan hasil prediksi kembali ke halaman index.html
    return render_template("index.html", model_names=model_names, prediction=prediction_result)

if __name__ == '__main__':
    # Menjalankan server Flask lokal dalam mode debug
    app.run(debug=True)