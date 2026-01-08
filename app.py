import json
import numpy as np
import tensorflow as tf
from scipy.integrate import odeint
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, no_update

# reduce tensorflow log noise
try:
    tf.get_logger().setLevel("ERROR")
except Exception:
    pass

DEFAULT_PARAMS = {
    "a": 0.2,
    "b": 0.2,
    "c": 5.7,
    "t_end": 100.0,
    "t_points": 2000,
    "split_ratio": 0.7,
    "window_size": 25,
    "val_split": 0.2,
    "initial_x": 0.0,
    "initial_y": 1.0,
    "initial_z": 0.0,
    "epochs": 100,
    "batch_size": 128,
    "lstm_dim": 128,
    "keep_rate": 0.9,
    "learning_rate": 0.001,
    "seed": 42
}


def rossler(state, t, a, b, c):
    x, y, z = state
    dxdt = -y - z
    dydt = x + a * y
    dzdt = b + z * (x - c)
    return [dxdt, dydt, dzdt]


def build_sequences(data, window_size):
    # Create (X, y) where y is the next step after each window
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)


def build_model(input_shape, lstm_dim, keep_rate, learning_rate):
    # Single multivariate model for x, y, z prediction
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(lstm_dim, input_shape=input_shape, return_sequences=True),
        tf.keras.layers.Dropout(1 - keep_rate),
        tf.keras.layers.LSTM(lstm_dim),
        tf.keras.layers.Dropout(1 - keep_rate),
        tf.keras.layers.Dense(3)
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse")
    return model


def validate_params(params):
    if not (0.0 < params["split_ratio"] < 1.0):
        return "split_ratio must be between 0 and 1."
    if not (0.0 < params["keep_rate"] <= 1.0):
        return "keep_rate must be in (0, 1]."
    if not (0.0 < params["val_split"] < 1.0):
        return "val_split must be between 0 and 1."
    if params["window_size"] < 2:
        return "window_size must be at least 2."
    if params["t_points"] <= params["window_size"] + 2:
        return "t_points must be larger than window_size + 2."
    if params["epochs"] < 1:
        return "epochs must be at least 1."
    if params["batch_size"] < 1:
        return "batch_size must be at least 1."
    if params["t_end"] <= 0:
        return "t_end must be positive."
    return None


def run_simulation(params):
    np.random.seed(params["seed"])
    tf.random.set_seed(params["seed"])

    t = np.linspace(0, params["t_end"], params["t_points"])
    initial_conditions = [params["initial_x"], params["initial_y"], params["initial_z"]]
    solution = odeint(rossler, initial_conditions, t, args=(params["a"], params["b"], params["c"]))
    data = np.column_stack((solution[:, 0], solution[:, 1], solution[:, 2]))

    split_idx = int(len(data) * params["split_ratio"])
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    if len(train_data) <= params["window_size"] + 1:
        raise ValueError("Training data too short for the selected window size.")

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    X_train, y_train = build_sequences(train_scaled, params["window_size"])

    model = build_model(
        (X_train.shape[1], X_train.shape[2]),
        params["lstm_dim"],
        params["keep_rate"],
        params["learning_rate"]
    )

    model.fit(
        X_train,
        y_train,
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        validation_split=params["val_split"],
        verbose=0
    )

    test_steps = len(test_data)
    window = data[split_idx - params["window_size"]:split_idx]
    window_scaled = scaler.transform(window)
    predictions_scaled = []

    for _ in range(test_steps):
        next_scaled = model.predict(window_scaled.reshape(1, *window_scaled.shape), verbose=0)[0]
        predictions_scaled.append(next_scaled)
        window_scaled = np.vstack([window_scaled[1:], next_scaled])

    predicted = scaler.inverse_transform(np.array(predictions_scaled))
    mse = np.mean((test_data - predicted) ** 2, axis=0)
    combined_mse = float(np.mean(mse))

    return {
        "t": t,
        "split_idx": split_idx,
        "train_data": train_data,
        "test_data": test_data,
        "predicted": predicted,
        "mse": mse,
        "combined_mse": combined_mse
    }


def build_time_series_figure(results):
    t = results["t"]
    split_idx = results["split_idx"]
    train = results["train_data"]
    test = results["test_data"]
    pred = results["predicted"]
    mse = results["mse"]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.1)

    t_train = t[:split_idx]
    t_test = t[split_idx:]

    labels = ["X", "Y", "Z"]
    for i in range(3):
        fig.add_trace(go.Scatter(x=t_train, y=train[:, i], mode="lines", name="Train"), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=t_test, y=test[:, i], mode="lines", name="Ground Truth"), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=t_test, y=pred[:, i], mode="lines", name="Prediction", line=dict(dash="dash")), row=i + 1, col=1)
        fig.update_yaxes(title_text=f"{labels[i]} (MSE: {mse[i]:.5f})", row=i + 1, col=1)

    fig.update_layout(
        height=700,
        margin=dict(l=40, r=30, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def build_3d_figure(results):
    train = results["train_data"]
    test = results["test_data"]
    pred = results["predicted"]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=train[:, 0], y=train[:, 1], z=train[:, 2], mode="lines", name="Train"))
    fig.add_trace(go.Scatter3d(x=test[:, 0], y=test[:, 1], z=test[:, 2], mode="lines", name="Ground Truth"))
    fig.add_trace(go.Scatter3d(x=pred[:, 0], y=pred[:, 1], z=pred[:, 2], mode="lines", name="Prediction"))
    fig.update_layout(
        height=700,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z")
    )
    return fig


def numeric_input(id_name, label, value, step="any"):
    return html.Div(
        className="field",
        children=[
            html.Label(label, htmlFor=id_name),
            dcc.Input(id=id_name, type="number", value=value, step=step, className="input")
        ]
    )


app = Dash(__name__)
app.title = "Rossler Attractor Lab"

app.layout = html.Div(
    className="app",
    children=[
        html.Div(
            className="sidebar",
            children=[
                html.Div(
                    className="title-block",
                    children=[
                        html.Div("Rossler Attractor Lab", className="title"),
                        html.Div("Chaotic dynamics + LSTM forecasting", className="subtitle")
                    ]
                ),
                html.Div(
                    className="panel",
                    children=[
                        html.Div("Simulation", className="panel-title"),
                        numeric_input("a", "a", DEFAULT_PARAMS["a"]),
                        numeric_input("b", "b", DEFAULT_PARAMS["b"]),
                        numeric_input("c", "c", DEFAULT_PARAMS["c"]),
                        numeric_input("t_end", "t_end", DEFAULT_PARAMS["t_end"], step=1),
                        numeric_input("t_points", "t_points", DEFAULT_PARAMS["t_points"], step=1),
                        numeric_input("split_ratio", "split_ratio", DEFAULT_PARAMS["split_ratio"], step=0.01),
                        numeric_input("window_size", "window_size", DEFAULT_PARAMS["window_size"], step=1),
                        numeric_input("initial_x", "initial_x", DEFAULT_PARAMS["initial_x"]),
                        numeric_input("initial_y", "initial_y", DEFAULT_PARAMS["initial_y"]),
                        numeric_input("initial_z", "initial_z", DEFAULT_PARAMS["initial_z"]),
                    ]
                ),
                html.Div(
                    className="panel",
                    children=[
                        html.Div("Model", className="panel-title"),
                        numeric_input("epochs", "epochs", DEFAULT_PARAMS["epochs"], step=1),
                        numeric_input("batch_size", "batch_size", DEFAULT_PARAMS["batch_size"], step=1),
                        numeric_input("lstm_dim", "lstm_dim", DEFAULT_PARAMS["lstm_dim"], step=1),
                        numeric_input("keep_rate", "keep_rate", DEFAULT_PARAMS["keep_rate"], step=0.01),
                        numeric_input("learning_rate", "learning_rate", DEFAULT_PARAMS["learning_rate"], step=0.0001),
                        numeric_input("val_split", "val_split", DEFAULT_PARAMS["val_split"], step=0.01),
                        numeric_input("seed", "seed", DEFAULT_PARAMS["seed"], step=1)
                    ]
                ),
                html.Div(
                    className="actions",
                    children=[
                        html.Button("Run Simulation", id="run-button", className="btn-primary"),
                        html.Button("Download CSV", id="download-button", className="btn-secondary"),
                        dcc.Download(id="download-data")
                    ]
                ),
                html.Div(id="status", className="status")
            ]
        ),
        html.Div(
            className="content",
            children=[
                html.Div(
                    className="metrics",
                    children=[
                        html.Div("MSE (X)", className="metric-title"),
                        html.Div("-", id="mse-x", className="metric-value"),
                        html.Div("MSE (Y)", className="metric-title"),
                        html.Div("-", id="mse-y", className="metric-value"),
                        html.Div("MSE (Z)", className="metric-title"),
                        html.Div("-", id="mse-z", className="metric-value"),
                        html.Div("Combined", className="metric-title"),
                        html.Div("-", id="mse-combined", className="metric-value")
                    ]
                ),
                dcc.Loading(
                    type="circle",
                    children=[
                        dcc.Graph(id="timeseries-graph", config={"displaylogo": False}),
                        dcc.Graph(id="plot-3d", config={"displaylogo": False})
                    ]
                ),
            ]
        ),
        dcc.Store(id="results-store")
    ]
)


@app.callback(
    Output("timeseries-graph", "figure"),
    Output("plot-3d", "figure"),
    Output("status", "children"),
    Output("results-store", "data"),
    Output("mse-x", "children"),
    Output("mse-y", "children"),
    Output("mse-z", "children"),
    Output("mse-combined", "children"),
    Input("run-button", "n_clicks"),
    State("a", "value"),
    State("b", "value"),
    State("c", "value"),
    State("t_end", "value"),
    State("t_points", "value"),
    State("split_ratio", "value"),
    State("window_size", "value"),
    State("initial_x", "value"),
    State("initial_y", "value"),
    State("initial_z", "value"),
    State("epochs", "value"),
    State("batch_size", "value"),
    State("lstm_dim", "value"),
    State("keep_rate", "value"),
    State("learning_rate", "value"),
    State("val_split", "value"),
    State("seed", "value"),
    prevent_initial_call=True
)
def on_run(n_clicks, a, b, c, t_end, t_points, split_ratio, window_size,
           initial_x, initial_y, initial_z, epochs, batch_size, lstm_dim,
           keep_rate, learning_rate, val_split, seed):
    try:
        params = {
            "a": float(a),
            "b": float(b),
            "c": float(c),
            "t_end": float(t_end),
            "t_points": int(t_points),
            "split_ratio": float(split_ratio),
            "window_size": int(window_size),
            "initial_x": float(initial_x),
            "initial_y": float(initial_y),
            "initial_z": float(initial_z),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lstm_dim": int(lstm_dim),
            "keep_rate": float(keep_rate),
            "learning_rate": float(learning_rate),
            "val_split": float(val_split),
            "seed": int(seed)
        }
    except (TypeError, ValueError):
        return no_update, no_update, "Invalid parameter values.", None, "-", "-", "-", "-"

    error = validate_params(params)
    if error:
        return no_update, no_update, error, None, "-", "-", "-", "-"

    try:
        results = run_simulation(params)
    except Exception as exc:
        return no_update, no_update, f"Error: {exc}", None, "-", "-", "-", "-"

    fig_ts = build_time_series_figure(results)
    fig_3d = build_3d_figure(results)

    mse_x, mse_y, mse_z = results["mse"]
    combined = results["combined_mse"]

    # serialize data for download
    store_data = {
        "t": results["t"].tolist(),
        "split_idx": int(results["split_idx"]),
        "train_data": results["train_data"].tolist(),
        "test_data": results["test_data"].tolist(),
        "predicted": results["predicted"].tolist()
    }

    status = "Done"
    return (
        fig_ts,
        fig_3d,
        status,
        json.dumps(store_data),
        f"{mse_x:.5f}",
        f"{mse_y:.5f}",
        f"{mse_z:.5f}",
        f"{combined:.5f}"
    )


@app.callback(
    Output("download-data", "data"),
    Input("download-button", "n_clicks"),
    State("results-store", "data"),
    prevent_initial_call=True
)
def on_download(n_clicks, store_data):
    if not store_data:
        return no_update

    data = json.loads(store_data)
    t = np.array(data["t"])
    split_idx = data["split_idx"]
    train = np.array(data["train_data"])
    test = np.array(data["test_data"])
    pred = np.array(data["predicted"])

    total_len = len(t)
    pred_full = np.full((total_len, 3), np.nan)
    pred_full[split_idx:] = pred

    data_full = np.vstack([train, test])
    out = np.column_stack([t, data_full, pred_full])

    header = "t,x,y,z,pred_x,pred_y,pred_z"
    csv = header + "\n" + "\n".join(
        ",".join("" if np.isnan(x) else f"{x:.8f}" for x in row) for row in out
    )
    return dict(content=csv, filename="rossler_data.csv")


if __name__ == "__main__":
    app.run(debug=True)
