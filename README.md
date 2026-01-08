# Rossler Attractor Visualization

A modern web UI (Dash + Plotly) that simulates the Rossler attractor, trains an LSTM to forecast future states, and visualizes results in 2D and 3D.

## Features
- Solve the Rossler system with configurable parameters
- Train a multivariate LSTM on the simulated trajectory
- Forecast the future trajectory with iterative prediction
- View x/y/z series plus a 3D phase plot
- Export data (CSV) and use Plotly's built-in image export
- Reproducible runs via a fixed random seed

## Requirements
- Python 3.11
- See `requirements.txt`

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python app.py
```
Then open `http://127.0.0.1:8050` in your browser.

## Legacy Desktop UI
If you need the older PyQt version, run:
```bash
python rossler_attractor.py
```

## Notes
- Training performance depends on your CPU/GPU and the chosen hyperparameters.
- The model forecasts future states by iterating one-step predictions over the test horizon.

## Project Structure
- `app.py`: Dash web application
- `assets/style.css`: App styling
- `rossler_attractor.py`: Legacy PyQt application
- `requirements.txt`: Python dependencies
