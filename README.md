# 🌍 AI-Powered Air Quality Index (AQI) Prediction System

An AI-powered web application that predicts the **Air Quality Index (AQI)** of different locations using Machine Learning. The project analyzes environmental data, performs feature engineering, and uses a trained regression model to estimate AQI values with an interactive web interface built using **Gradio**.

---

## 📌 Overview

Air pollution is one of the leading environmental challenges worldwide. This project leverages Machine Learning to predict AQI based on various environmental and geographical features, helping users understand air quality trends and pollution levels.

The application provides an intuitive interface where users can enter location-specific information and receive an estimated AQI along with visual insights.

---

## ✨ Features

- 🌍 Predict Air Quality Index using Machine Learning
- 📊 Interactive Gradio Web Interface
- 📅 Date-based Feature Engineering
- 📍 State & Area-based Predictions
- 🧪 Automatic Data Preprocessing
- 📈 Performance Evaluation (MAE, RMSE, R² Score)
- 📉 Data Visualization using Matplotlib
- 🤖 HistGradientBoostingRegressor Model
- ⚡ Fast Local Predictions

---

## 🖼️ Project Preview

> Add screenshots here after running the application.

Example:

```
screenshots/home.png
screenshots/prediction.png
screenshots/results.png
```

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- HistGradientBoostingRegressor

### Data Processing
- Pandas
- NumPy

### Visualization
- Matplotlib

### Web Interface
- Gradio

---

## 📂 Project Structure

```
Project/
│
├── AQIfinal.py                # Main application
├── DATAset.csv                # Dataset
├── best_aqi_model.pkl         # Trained ML model
├── CSE275Project.pdf          # Project Report
├── Project Report275.pdf
├── Project Report aqi.docx
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AQI-Prediction-System.git
```

### 2. Navigate to the project folder

```bash
cd AQI-Prediction-System
```

### 3. Create a virtual environment (Optional)

```bash
python -m venv venv
```

Activate it:

Windows

```bash
venv\Scripts\activate
```

Linux/Mac

```bash
source venv/bin/activate
```

---

### 4. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn gradio
```

---

### 5. Run the application

```bash
python AQIfinal.py
```

The Gradio interface will automatically open in your browser.

---

## 🧠 Machine Learning Workflow

- Data Cleaning
- Feature Engineering
- Label Encoding
- Seasonal Feature Extraction
- Pollutant Feature Generation
- Model Training
- Cross Validation
- AQI Prediction
- Performance Evaluation

---

## 📊 Evaluation Metrics

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- R² Score
- 5-Fold Cross Validation

---

## 🚀 Future Improvements

- Real-time AQI prediction using weather APIs
- Interactive pollution heatmaps
- Deep Learning models
- Forecast AQI for upcoming days
- Mobile-responsive dashboard
- Cloud deployment
- User authentication
- Historical trend analysis

---

## 📚 Learning Outcomes

This project demonstrates practical knowledge of:

- Machine Learning
- Data Cleaning
- Feature Engineering
- Regression Models
- Model Evaluation
- Python Development
- Data Visualization
- Interactive AI Applications

---

## 👥 Contributors

Developed as an academic Machine Learning project.

- Dakshita Batra
- Harleen Kaur Pannu

---

## 📄 License

This project is developed for educational and learning purposes.

---

## ⭐ Support

If you found this project useful, consider giving this repository a ⭐ on GitHub.
