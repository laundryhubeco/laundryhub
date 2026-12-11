
from forecasting import (
    fetch_all_orders,
    build_daily_data,
    build_prediction_features,
    load_final_model,
    generate_forecast
)

print("=" * 55)
print("PENGUJIAN FORECASTING LAUNDRYHUB")
print("=" * 55)

# 1. Uji koneksi dan pengambilan data
print("\n[1] Mengambil data Supabase...")

orders = fetch_all_orders()

print("Jumlah pesanan:", len(orders))
print("Kolom:", orders.columns.tolist())

# 2. Uji agregasi harian
print("\n[2] Membentuk data harian...")

daily, orders = build_daily_data(orders)

print("Jumlah hari:", len(daily))
print("Tanggal awal:", daily["date"].min())
print("Tanggal akhir:", daily["date"].max())

print("\n10 data harian terakhir:")
print(daily.tail(10).to_string(index=False))

# 3. Uji fitur
print("\n[3] Membentuk 14 fitur...")

X, forecast_date = build_prediction_features(daily)

print("Tanggal prediksi:", forecast_date.date())
print("Jumlah fitur:", len(X.columns))
print("Nama fitur:", X.columns.tolist())

print("\nNilai fitur:")
print(X.to_string(index=False))

# 4. Uji model
print("\n[4] Memuat model final...")

model, metadata = load_final_model()

print("Model:", metadata["model_name"])
print("Target:", metadata["target"])

# 5. Uji prediksi
print("\n[5] Menjalankan forecasting...")

result = generate_forecast()

print("\nHASIL FORECASTING:")
for key, value in result.items():
    print(f"{key}: {value}")

print("\n" + "=" * 55)
print("PENGUJIAN SELESAI")
print("=" * 55)
