# Predictive Food Safety Monitoring System

This project integrates **NYC DOHMH Restaurant Inspection Results** with simulated **IoT sensor data** to build a predictive monitoring system.  
It combines **data science, machine learning, and visualization tools** to classify restaurants into food safety risk categories, display insights on maps, and provide regulators, vendors, and consumers with actionable information.

---

## 📂 Project Structure

CIS610/
│
├── data/                   # All datasets (raw & processed)
│   ├── raw/                # Original datasets (unchanged)
│   │   ├── inspections.csv
│   │   └── iot_mock_data.csv
│   ├── processed/          # Cleaned/merged datasets
│   │   └── merged_pipeline_data.csv
│   └── external/           # Any reference or third-party data
│
├── scripts/                # Python scripts
│   ├── eda_analysis.py     # For EDA
│   ├── ml_analysis.py      # For ML models
│   ├── pipeline.py         # Data cleaning/merging
│   └── utils.py            # Helper functions (plotting, loading data,etc.)
|
|
├── config/
│   ├── paths.py
│   ├── ml_params.py
│   └── settings.py
|
├── logs/
│   ├── pipeline.log
│   └── ml_training.log
|
├── notebooks/              # Jupyter notebooks (exploration, prototyping)
│   ├── eda.ipynb
│   └── modeling.ipynb
│
├── models/                 # Trained model files
│   └── random_forest.pkl
│
├── plots/                  # Saved charts & figures
│   ├── eda/
│   └── ml/
│
├── app/                    # Web app (Flask/Dash/Streamlit)
│   ├── app.py              # Flask main entry
│   ├── templates/          # HTML templates
│   └── static/             # CSS/JS if needed
|
├── fastapi_app/
│   ├── __init__.py   ✅ new
│   ├── main.py
│   └── routers/
│       ├── __init__.py  ✅ also add here
│       ├── chat.py
│       └── facilities.py
|
├── tests/                  # Unit tests
│   └── test_pipeline.py
|
├── docs/
│   ├── system_architecture.png
│   └── methodology.md
|
├── .venv/                  # Virtual environment
├── requirements.txt        # Project dependencies
├── README.md               # Project overview
└── .gitignore              # If using Git


---
---

## ⚙️ Tools & Libraries
- **Language**: Python 3.11
- **Libraries**:
  - Data handling: `pandas`, `numpy`
  - Visualization: `matplotlib`, `seaborn`
  - Machine learning: `scikit-learn`
  - Stats testing: `scipy`
  - Web app: `Flask` (optional)

---

## 🔑 Features
1. **IoT Simulation**  
   Generates synthetic IoT sensor readings (temperature, humidity, etc.) for each restaurant.

2. **Data Cleaning & Preprocessing**  
   Handles missing values, standardizes dates, creates risk flags and temporal fields.

3. **Exploratory Data Analysis (EDA)**  
   - Distribution of inspection scores  
   - Correlation heatmaps  
   - Trends by borough and time  

4. **Hypothesis Testing**  
   T-tests comparing inspection scores of normal vs. high-risk restaurants.

5. **Predictive Modeling**  
   - Models: Random Forest, SVM, MLP  
   - Metrics: Accuracy, Precision, Recall, AUC  
   - Outputs: Confusion matrices, performance CSVs  

---

## 🚀 How to Run
1. Clone repo / place files in a folder.
2. Open terminal:
   ```bash
   cd C:\Projects\CIS610
   .venv\Scripts\activate



## 🚀 How to Run

### 1. Setup Environment
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
source .venv/bin/activate # Mac/Linux
pip install -r requirements.txt


#Generate IoT Simulation Data
cd scripts
python iot_simulation.py
This creates:
--iot_mock_data_full.csv
--merged_inspection_iot_data_full.csv

#1. Run EDA
python scripts/EDA_FoodSafety_Project.py
--This generates:Summary statistics
---Trend and pattern visualizations
---Hypothesis testing results
--Outputs saved in: artifacts/plots/

#2. Train Machine Learning Model
--python scripts/ml_model_dev.py
---Models used:Random Forest, Support Vector Machine (SVM) ,Convolutional Neural Networks (CNN)
--Evaluation metrics: Accuracy, Precision, Recall, AUC


#3. Run Exploratory Data Analysis (EDA)
python ml_analysis.py
Outputs:
--EDA visualizations (artifacts/eda_score_dist.png, etc.)
--Model performance (artifacts/binary_results.csv)

#4. Run Flask App
python app.py
Visit: http://127.0.0.1:5000

Features:
--Search by restaurant name or cuisine
--Filter by borough, grade, or IoT risk
--"Near Me" function with geolocation
--Interactive hygiene ratings map

📊 Tools & Libraries
--Python 3.11
--pandas, NumPy
--seaborn, matplotlib
--scikit-learn
--Flask
--folium (maps)

---📊 Technologies Used

Language: Python 3.11

Libraries: pandas, numpy, seaborn, matplotlib, scikit-learn, flask, geopandas, folium

Visualization: Google Maps API, Plotly, Folium

Environment: VS Code + Jupyter Notebooks

#📈 Example Visualizations

📌 Heatmaps of inspection scores by borough

📌 Time series of inspection scores by month

📌 IoT risk flag distributions

📌 Interactive map of restaurants with grades and IoT risk overlays


#👥 Contributors

Ebenezer Ntiamoah – Data Science & App Development

Course: CIS 610 – Data Science Applications

Park University, 2025


#🔮 Future Enhancements

Real IoT device integration with MQTT/Kafka

Blockchain-based food traceability

Cloud deployment with Docker/Kubernetes

## ⚙️ Installation

### 1. Clone Repository
```bash
git clone https://github.com/your-username/food-safety-predictive.git
cd food-safety-predictive
