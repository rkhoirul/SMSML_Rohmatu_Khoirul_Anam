# modelling_tuning.py

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Memuat dataset yang sudah dibersihkan
print("Memuat dataset...")
df = pd.read_csv('membangun_model/heart_disease_preprocessing/heart_cleaned_automated.csv')

# 2. Memisahkan fitur (X) dan target (y)
X = df.drop('target', axis=1)
y = df['target']

# 3. Membagi data menjadi data latih dan data uji (80% latih, 20% uji)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Parameter tuning dengan GridSearchCV
param_grid = {
    'C': [0.1, 1, 10],
    'solver': ['lbfgs', 'liblinear'],
    'max_iter': [100, 200, 300]
}

grid_search = GridSearchCV(LogisticRegression(random_state=42), param_grid, cv=5, scoring='accuracy')

# 5. Mulai eksperimen dengan MLflow
with mlflow.start_run():
    print("Memulai pelatihan model Logistic Regression dengan tuning parameter...")

    # Melatih model dengan GridSearchCV
    grid_search.fit(X_train, y_train)
    
    # Model terbaik
    best_model = grid_search.best_estimator_

    # Melakukan prediksi pada data uji
    y_pred = best_model.predict(X_test)
    
    # Menghitung akurasi
    accuracy = accuracy_score(y_test, y_pred)
    
    # Manual logging untuk metrik dan parameter terbaik
    mlflow.log_param("best_C", grid_search.best_params_['C'])
    mlflow.log_param("best_solver", grid_search.best_params_['solver'])
    mlflow.log_param("best_max_iter", grid_search.best_params_['max_iter'])
    mlflow.log_metric("accuracy", accuracy)
    
    # Mencatat model terbaik
    mlflow.sklearn.log_model(best_model, "best_model")
    
    print(f"Akurasi Model Terbaik: {accuracy:.4f}")
    print(f"Best Parameters: {grid_search.best_params_}")

print("\nEksperimen selesai. Jalankan 'mlflow ui' untuk melihat hasilnya.")
