<div align="center">

# 📈 Market Forecast: S&P 500 Stock Price Prediction

**An interactive Streamlit dashboard that forecasts S&P 500 closing prices with a Random Forest model trained on 25+ years of market data.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)
![Git LFS](https://img.shields.io/badge/Dataset-Git%20LFS-F64935?logo=git&logoColor=white)

🎓 *Final project for the University Artificial Intelligence (AI) Course Lab*

### 🚀 [Open the live demo](https://mdfarhadhossenimon.netlify.app/market-forecast/)

Runs in your browser. The first load takes about 30 seconds.

</div>

---

## 📌 Overview

**Market Forecast** lets you pick any of **503 S&P 500 companies** and see where its price may head over the next **1 to 30 business days**.

For the selected stock, the app builds features from past returns, trains a `RandomForestRegressor` on the fly, checks it against a simple "no change" baseline, and then draws the history and the forecast together on one interactive chart.

## ✨ Features

| | Feature | Details |
|---|---|---|
| 🔎 | **Stock picker** | Searchable list of 503 S&P 500 symbols with company names |
| 🗓️ | **Forecast horizon** | Slider from 1 to 30 business days (weekends skipped) |
| 🤖 | **On-the-fly training** | A Random Forest is trained for each stock when you select it |
| 📊 | **Honest metrics** | Latest close, N-day forecast with % change, model MAE vs. no-change MAE |
| 📈 | **Interactive chart** | Plotly chart of recent history plus the dashed forecast line |
| ⚡ | **Fast reloads** | Market data is cached with `st.cache_data` for one hour |
| 🎨 | **Custom UI** | Dark sidebar, metric cards and a clean light dashboard |

## 🧠 How the model works

1. **Load data**: daily OHLCV prices for every symbol (2000 to 2026) from `sp500_stocks.csv`.
2. **Engineer features** (past data only, so there is no look-ahead):
   - Lagged daily returns: 1, 2, 3, 5, 10 and 20 days
   - Momentum over 5 and 20 days
   - Rolling volatility over 5 and 20 days
3. **Train**: a `RandomForestRegressor` (200 trees) predicts the **next day's return**, using the first 80% of history in time order.
4. **Validate**: the last 20% is used to compute the mean absolute error (MAE) in dollars, compared with a baseline that assumes tomorrow's price equals today's.
5. **Forecast**: predictions are made one business day at a time, each feeding the next (recursive forecasting).

> ⚠️ This is an educational project. Forecasts are not financial advice.

## 🛠️ Tech Stack

- **Python**: core language
- **Streamlit**: web dashboard
- **Pandas & NumPy**: data handling and feature engineering
- **scikit-learn**: Random Forest model and metrics
- **Plotly**: interactive charts
- **TensorFlow / Keras**: experimental LSTM helpers in `model.py`

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or newer
- [Git LFS](https://git-lfs.com/) (the stock dataset is about 290 MB)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/MdFarhadHossenImon/Stock-Price-Prediction-500-Comp.git
cd Stock-Price-Prediction-500-Comp

# 2. Download the dataset tracked by Git LFS
git lfs install
git lfs pull

# 3. Create and activate a virtual environment
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run the app
streamlit run main.py
```

The dashboard opens at **http://localhost:8501**.

To host the browser version, run `python build_web_data.py` once and publish the folder as a static site.

> 💡 You can also open the repo in **GitHub Codespaces**. The included dev container installs everything and starts the app automatically.

## 📂 Project Structure

```text
Stock-Price-Prediction-500-Comp/
├── .devcontainer/
│   └── devcontainer.json      # Codespaces / VS Code dev container setup
├── new dataset stock/
│   ├── sp500_stocks.csv       # Daily OHLCV history, 2000 to 2026 (Git LFS)
│   └── sp500_companies.csv    # Company names and metadata
├── index.html                 # Runs the app in the browser with stlite
├── data_source.py             # Loads the dataset
├── build_web_data.py          # Splits the dataset into small files for the web version
├── main.py                    # Streamlit dashboard + Random Forest pipeline
├── model.py                   # Experimental LSTM helper functions (Keras)
├── requirements.txt           # Python dependencies
├── .gitattributes             # Git LFS tracking rules
└── README.md
```

## 📊 Dataset

| File | Contents |
|---|---|
| `sp500_stocks.csv` | Date, open, high, low, close, volume and symbol for 503 S&P 500 companies, 2000 to 2026 |
| `sp500_companies.csv` | Symbol to company name mapping (plus sector and other metadata) |

## 🔮 Future Scope

- 📡 Live market data from a stock API
- 📈 Compare several stocks side by side
- 🧪 Try LSTM, XGBoost and other models and compare them

## 👨‍💻 Developers

| Name | LinkedIn | GitHub |
|---|---|---|
| **Md Farhad Hossen Imon** | [LinkedIn](https://www.linkedin.com/in/md-farhad-hossen-imon-403a25259/) | [@MdFarhadHossenImon](https://github.com/MdFarhadHossenImon) |
| **Md. Iftaker Hossain** | [LinkedIn](https://www.linkedin.com/in/ifhhamim/) | [@ifhhamim](https://github.com/ifhhamim) |

## 📜 License

This project is licensed under the MIT License.

<div align="center">

⭐ If you found this project useful, please give it a star!

</div>
