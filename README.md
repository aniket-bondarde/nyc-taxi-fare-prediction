# 🚕 NYC Taxi Fare Prediction

A machine learning project that predicts NYC taxi fares based on trip details like pickup/dropoff location, time, distance, and more — with an interactive **Streamlit web app** to try it live.

---

## 🎯 Project Overview

This project uses NYC TLC (Taxi & Limousine Commission) open data to build a fare prediction model. The app lets you input trip details and get an estimated fare breakdown including surcharges, tolls, and fees — just like a real taxi meter.

---

## 🖥️ Live App Demo

> Run the app locally using the steps below.

**Sample predictions the app handles:**
- JFK ↔ Manhattan flat fare trips ($70 base)
- Rush hour & night surcharge detection
- Airport fee calculation (JFK, LGA, EWR)
- Congestion surcharge for Manhattan dropoffs

---

## 📁 Project Structure

```
NYC Taxi Fare Prediction/
│
├── app/
│   └── app.py                  # Streamlit web application
│
├── models/
│   └── model.pkl               # Trained XGBoost model
│
├── notebooks/
│   ├── eda_feature_engineering.ipynb     # Exploratory Data Analysis
│   ├── final_model_training.ipynb        # Model training pipeline
│   └── model_evaluation.ipynb           # Model evaluation & metrics
│
├── requirements.txt
└── README.md
```

> ⚠️ The `data/` folder is excluded from this repo due to large file size.  
> Dataset source: [NYC TLC Trip Record Data](https://www.kaggle.com/datasets/sohaibanwaar1203/taxidemandfarepredictiondataset)

---

## ⚙️ Features Used in the Model

| Feature | Description |
|---|---|
| `distance_km` | Trip distance in kilometers |
| `hour`, `day` | Time of trip |
| `is_rush_hour` | 4 PM – 8 PM on weekdays |
| `is_night` | 8 PM – 6 AM |
| `pickup/dropoff location` | Manhattan, JFK, LGA, EWR |
| `passenger_count` | Number of passengers |
| `payment_type` | Card or Cash |
| `VendorID`, `RateCodeID` | Taxi vendor and rate code |
| `jfk_flat_fare_trip` | JFK ↔ Manhattan flat fare flag |

---

## 🤖 Model

- **Algorithm:** XGBoost 
- **Target:** Total taxi fare amount (USD)
- **Training Data:** NYC TLC Yellow Taxi Trip Records
---

## 📦 Requirements

See `requirements.txt` for all dependencies. Main ones:
- `streamlit`
- `xgboost`
- `scikit-learn`
- `pandas`, `numpy`

---

## 📊 Notebooks Walkthrough

| Notebook | What it covers |
|---|---|
| `eda_feature_engineering.ipynb` | Data exploration, cleaning, feature creation |
| `model_evaluation.ipynb` | Testing models|
| `final_model_training.ipynb` | Model training,RMSE, MAE, feature importance|


---

## 📌 Fare Breakdown Logic (NYC TLC Rules)

| Charge | Amount |
|---|---|
| Night Surcharge | $1.00 (8 PM – 6 AM) |
| Rush Hour Surcharge | $2.50 (4–8 PM Weekdays) |
| Congestion Surcharge | $2.50 (Manhattan dropoff) |
| MTA Tax | $0.50 |
| Improvement Fee | $1.00 |
| Airport Fee | $1.75 (JFK/LGA pickup) |
| JFK Flat Fare | $70.00 base (JFK ↔ Manhattan) |
| Newark Tolls | ~$10.00 estimated |

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
