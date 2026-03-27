# 🏠 House Price Predictor

A machine learning web app built with **Streamlit** that predicts house prices using a **Gradient Boosting** model. Input property details like area, location, quality, and amenities to get an instant price estimate in ₹, complete with a full price breakdown, feature importance chart, and model performance metrics.

---

## 📸 Features

- 🤖 **Gradient Boosting ML model** trained on 1,000 synthetic housing samples
- 💰 **Instant price prediction** in Indian Rupees (₹)
- 📊 **Feature importance chart** — see which factors matter most
- 🧾 **Price breakdown** — understand how each feature contributes
- 📈 **Model metrics** — R², MAE, and RMSE displayed live
- 🔁 **Auto-retrains** on first run if no saved model is found
- 🌑 **Dark-themed UI** built with custom Streamlit CSS

---

## 📁 Project Structure

```
house_predictor/
├── app.py               ← Streamlit frontend UI
├── model.py             ← ML model: training, prediction, feature engineering
├── requirements.txt     ← Python dependencies
├── house_price_model.pkl   ← Saved model (auto-generated on first run)
├── scaler.pkl              ← Saved scaler (auto-generated on first run)
└── feature_cols.pkl        ← Saved feature list (auto-generated on first run)
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip

### Step 1 — Clone or download the project
```bash
git clone https://github.com/your-username/house-price-predictor.git
cd house-price-predictor
```
Or simply place `app.py`, `model.py`, and `requirements.txt` in the same folder.

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — (Optional) Pre-train the model
```bash
python model.py
```
This saves the trained model files to disk. If you skip this step, Streamlit will train the model automatically on first launch.

### Step 4 — Run the app
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## 🧠 How It Works

### ML Pipeline

```
Generate Data → Feature Engineering → Train Model → Evaluate → Predict
```

1. **Data Generation** — 1,000 synthetic house records with realistic price formulas
2. **Feature Engineering** — creates derived features:
   - `house_age` = 2024 − year built
   - `is_remodeled` = 1 if remodeled after build year
   - `total_sf` = area + basement
   - `bed_bath_ratio` = bedrooms / bathrooms
   - `qual_cond` = quality × condition
3. **Model Training** — `GradientBoostingRegressor` with 200 trees, learning rate 0.1
4. **Evaluation** — tested on 20% held-out data, reports R², MAE, RMSE
5. **Prediction** — takes user inputs, engineers features, scales, and predicts

### Input Features

| Feature | Description |
|---|---|
| Area (sq ft) | Living area size |
| Location Tier | Rural / Suburban / Urban / Premium |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Year Built | Construction year |
| Year Remodeled | Last renovation year |
| Overall Quality | 1–10 rating |
| Overall Condition | 1–10 rating |
| Garage | Number of cars |
| Basement Area | Basement sq ft |
| Fireplaces | Number of fireplaces |
| Pool | Has pool or not |

---

## 📊 Model Performance

| Metric | Description | Typical Value |
|---|---|---|
| R² | Variance explained by model | ~0.92 |
| MAE | Average prediction error | ~₹3–5 L |
| RMSE | Root mean squared error | ~₹4–7 L |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Streamlit | Web UI framework |
| scikit-learn | ML model & preprocessing |
| NumPy / Pandas | Data handling |
| Matplotlib | Charts & visualizations |
| Joblib | Model serialization |

---

## 🚀 Deployment (Optional)

### Deploy to Streamlit Cloud (Free)
1. Push your project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Click **Deploy** — your app goes live with a public URL

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `streamlit: command not found` | Run `pip install streamlit` |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
| Model not found error | Run `python model.py` first to generate model files |
| Slow first load | Normal — model trains on first run, subsequent loads are instant |

---

## 📄 License

This project is open source and free to use for educational and personal purposes.

---

## 🙌 Acknowledgements

- Inspired by the [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) competition
- Built with [Streamlit](https://streamlit.io) and [scikit-learn](https://scikit-learn.org
