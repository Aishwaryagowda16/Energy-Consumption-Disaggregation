# Energy Consumption Disaggregation for Industrial Units

Estimates machine-wise power/energy (Motor, Pump, Compressor, Conveyor, HVAC)
from the aggregate power using machine learning, and shows it in a dashboard.

## Setup (Windows, VS Code terminal)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Put `industrial_energy_disaggregation_3000.csv` inside the `data/` folder.

## Run
```
python run_all.py              # preprocessing + analysis + training + prediction
streamlit run dashboard/app.py # dashboard
```
Or step by step: `python src/data_preprocessing.py`, `python src/analysis.py`,
`python src/train_model.py`, `python src/prediction.py`.

Graphs and metrics are saved in `results/`, the best model in `models/`.

## Model inputs / targets
* Inputs: Aggregate_Power_kW + time features + lag/lead/rolling features of the aggregate
* Targets: Motor_kW, Pump_kW, Compressor_kW, Conveyor_kW, HVAC_kW
* Not used as inputs (data leakage): Total_Machine_Power_kW, Energy_5min_kWh,
  *_Status columns, Base_Load_kW
* Train/test split is chronological (80/20). Metrics: MAE, RMSE, R2.
