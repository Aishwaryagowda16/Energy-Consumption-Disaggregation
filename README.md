# ⚡ Energy Consumption Disaggregation for Industrial Units

### An Intelligent Machine-Wise Energy Monitoring, Analysis and Prediction System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)
![Machine Learning](https://img.shields.io/badge/AI-Machine%20Learning-green)
![Status](https://img.shields.io/badge/Project-Completed-success)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Project Overview

Energy consumption management is an important aspect of modern industrial operations. Industrial units operate multiple machines simultaneously, making it difficult to monitor individual machine energy consumption using conventional monitoring systems.

This project, **Energy Consumption Disaggregation for Industrial Units**, provides an intelligent, data-driven solution for analysing total energy consumption and estimating machine-wise energy usage.

The system uses data preprocessing, feature engineering, machine learning and interactive visualisation to support energy monitoring, consumption analysis and abnormal usage identification.

The application provides an interactive Streamlit dashboard through which users can explore energy consumption patterns, compare machine performance, analyse energy distribution and view prediction results.

## 🎯 Project Objectives

- Analyse industrial energy consumption data.
- Estimate machine-wise energy consumption.
- Apply machine learning techniques for energy prediction.
- Visualise energy consumption patterns and trends.
- Compare actual and predicted energy consumption.
- Identify unusual energy consumption behaviour.
- Support efficient energy monitoring and decision-making.

## ✨ Key Features

### 1. Energy Consumption Monitoring
- Monitor overall energy consumption.
- Analyse energy usage over time.
- View machine-wise energy distribution.

### 2. Machine-Wise Energy Disaggregation
- Estimate individual machine energy consumption.
- Compare energy usage across machines.
- Identify machines with higher energy consumption.

### 3. Machine Learning Prediction
- Process and prepare energy datasets.
- Train machine learning models.
- Generate energy consumption predictions.
- Evaluate model performance.

### 4. Interactive Dashboard
- Streamlit-based user interface.
- Interactive charts and visualisations.
- Energy consumption analytics.
- Machine-wise performance comparison.

### 5. Data Visualisation and Analysis
- Actual vs. predicted energy consumption.
- Energy share analysis.
- Hourly energy consumption profiles.
- Correlation analysis.
- Feature importance visualisation.
- Model comparison results.

## 🏗️ System Architecture

```text
Industrial Energy Dataset
          |
          v
   Data Preprocessing
          |
          v
   Feature Engineering
          |
          v
   Machine Learning
          |
          v
 Energy Consumption Prediction
          |
          v
 Machine-Wise Disaggregation
          |
          v
 Interactive Streamlit Dashboard
          |
          v
   Analytics and Visualisation
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Plotly | Interactive visualisation |
| Streamlit | Dashboard development |
| Joblib | Model storage and loading |

## 📂 Project Structure

```text
Energy-Consumption-Disaggregation/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── hospital_energy_disaggregation_3000.csv
│   ├── industrial_energy_disaggregation_3000.csv
│   └── processed/
│       └── clean_data.csv
│
├── models/
│   └── best_model.joblib
│
├── results/
│   ├── actual_vs_predicted.png
│   ├── aggregate_over_time.png
│   ├── correlation.png
│   ├── energy_share.png
│   ├── feature_importance.png
│   ├── hourly_profile.png
│   ├── model_comparison.csv
│   └── model_comparison.png
│
├── src/
│   ├── analysis.py
│   ├── common.py
│   ├── data_preprocessing.py
│   ├── prediction.py
│   └── train_model.py
│
├── Final report/
│   └── Project report PDF files
│
├── requirements.txt
├── run_all.py
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or above
- Visual Studio Code
- Git
- Required Python packages

### Step 1: Clone the Repository

```bash
git clone https://github.com/Aishwaryagowda16/Energy-Consumption-Disaggregation.git
```

### Step 2: Navigate to the Project

```bash
cd Energy-Consumption-Disaggregation
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

### Step 7: Open the Application

Visit:

http://localhost:8501

## 📊 Results and Visualisations

The project generates visualisations to support industrial energy consumption analysis.

The available result files include:

- Actual vs. Predicted Energy Consumption
- Aggregate Energy Consumption Over Time
- Energy Consumption Share
- Correlation Analysis
- Feature Importance
- Hourly Consumption Profile
- Model Comparison
- Per-Machine Performance Metrics

All generated visualisation files are available in the `results/` directory.

## 📁 Dataset Information

The repository includes the following datasets:

- `industrial_energy_disaggregation_3000.csv`
- `hospital_energy_disaggregation_3000.csv`

The datasets are used for data preprocessing, model training, energy consumption analysis and prediction.

## 📄 Project Documentation

The complete project documentation and supporting PDF reports are available in the **Final report** folder.

[View Project Reports](./Final%20report/)

## 🚀 Future Enhancements

- Real-time industrial energy monitoring.
- IoT-based smart meter integration.
- Advanced deep learning prediction models.
- Automated abnormal consumption alerts.
- Electricity cost estimation and optimisation.
- Cloud-based energy monitoring.
- Downloadable PDF and Excel analytics reports.

## 🎓 Applications

- Manufacturing industries
- Industrial energy management
- Smart factories
- Hospital energy monitoring
- Machine-level energy analytics
- Energy efficiency assessment

## 👩‍💻 Author

**Aishwarya Gowda**

GitHub: [@Aishwaryagowda16](https://github.com/Aishwaryagowda16)

## 📌 Repository

[Energy Consumption Disaggregation for Industrial Units](https://github.com/Aishwaryagowda16/Energy-Consumption-Disaggregation)

## 📜 License

This project is intended for academic and educational purposes. Add an appropriate open-source license if you intend to distribute it under specific reuse terms.

---

⭐ **If you find this project useful, consider giving this repository a star!**

**Thank you for visiting this project.**