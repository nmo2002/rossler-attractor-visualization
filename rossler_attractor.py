import sys
import numpy as np
import tensorflow as tf
from scipy.integrate import odeint
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QGridLayout, QLabel,
    QLineEdit, QPushButton, QProgressBar, QHBoxLayout, QFileDialog,
    QMessageBox, QGroupBox, QFormLayout
)
from PyQt6.QtCore import QThread, pyqtSignal
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

# default parameters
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


# rossler system function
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


class TrainingStopCallback(tf.keras.callbacks.Callback):
    def __init__(self, should_stop):
        super().__init__()
        self.should_stop = should_stop

    def on_batch_end(self, batch, logs=None):
        if self.should_stop():
            self.model.stop_training = True


class ProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, progress_signal, total_epochs, base_progress, span):
        super().__init__()
        self.progress_signal = progress_signal
        self.total_epochs = max(1, total_epochs)
        self.base_progress = base_progress
        self.span = span

    def on_epoch_end(self, epoch, logs=None):
        progress = self.base_progress + int(((epoch + 1) / self.total_epochs) * self.span)
        self.progress_signal.emit(min(100, progress))


# worker thread for running the simulation
class SimulationThread(QThread):
    progress_signal = pyqtSignal(int)
    status_signal = pyqtSignal(str)
    result_signal = pyqtSignal(object)

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.stopped = False

    def stop(self):
        self.stopped = True

    def run(self):
        try:
            # set seeds for reproducibility
            np.random.seed(self.params["seed"])
            tf.random.set_seed(self.params["seed"])

            self.status_signal.emit("Solving differential equations...")
            self.progress_signal.emit(5)

            # simulate rossler system
            t = np.linspace(0, self.params["t_end"], self.params["t_points"])
            initial_conditions = [
                self.params["initial_x"],
                self.params["initial_y"],
                self.params["initial_z"]
            ]
            solution = odeint(
                rossler,
                initial_conditions,
                t,
                args=(self.params["a"], self.params["b"], self.params["c"])
            )
            data = np.column_stack((solution[:, 0], solution[:, 1], solution[:, 2]))

            if self.stopped:
                return

            self.status_signal.emit("Preparing data...")
            self.progress_signal.emit(15)

            # split data
            split_idx = int(len(data) * self.params["split_ratio"])
            train_data = data[:split_idx]
            test_data = data[split_idx:]

            if len(train_data) <= self.params["window_size"] + 1:
                raise ValueError("Training data too short for the selected window size.")

            # scale data based on training set
            scaler = MinMaxScaler()
            train_scaled = scaler.fit_transform(train_data)

            X_train, y_train = build_sequences(train_scaled, self.params["window_size"])

            if self.stopped:
                return

            self.status_signal.emit("Training LSTM model...")
            self.progress_signal.emit(20)

            # build and train model
            model = build_model(
                (X_train.shape[1], X_train.shape[2]),
                self.params["lstm_dim"],
                self.params["keep_rate"],
                self.params["learning_rate"]
            )

            callbacks = [
                TrainingStopCallback(lambda: self.stopped),
                ProgressCallback(self.progress_signal, self.params["epochs"], 20, 60)
            ]

            model.fit(
                X_train,
                y_train,
                epochs=self.params["epochs"],
                batch_size=self.params["batch_size"],
                validation_split=self.params["val_split"],
                callbacks=callbacks,
                verbose=0
            )

            if self.stopped:
                return

            self.status_signal.emit("Forecasting future states...")
            self.progress_signal.emit(85)

            # iterative forecasting for the test horizon
            test_steps = len(test_data)
            window = data[split_idx - self.params["window_size"]:split_idx]
            window_scaled = scaler.transform(window)
            predictions_scaled = []

            for _ in range(test_steps):
                if self.stopped:
                    return
                next_scaled = model.predict(window_scaled.reshape(1, *window_scaled.shape), verbose=0)[0]
                predictions_scaled.append(next_scaled)
                window_scaled = np.vstack([window_scaled[1:], next_scaled])

            predicted = scaler.inverse_transform(np.array(predictions_scaled))

            # mse calculations
            mse = np.mean((test_data - predicted) ** 2, axis=0)
            combined_mse = float(np.mean(mse))

            self.progress_signal.emit(100)
            self.status_signal.emit("Done")

            # return results
            self.result_signal.emit({
                "t": t,
                "split_idx": split_idx,
                "train_data": train_data,
                "test_data": test_data,
                "predicted": predicted,
                "mse": mse,
                "combined_mse": combined_mse
            })
        except Exception as e:
            self.result_signal.emit({"error": str(e)})


# main application window
class RosslerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rossler Attractor Simulation")
        self.setGeometry(100, 100, 1300, 850)
        self.simulation_thread = None
        self.last_results = None
        self.init_ui()

    def init_ui(self):
        # main widget
        main_widget = QWidget(self)
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)

        # parameter group
        param_group = QGroupBox("Simulation and Model Parameters")
        param_layout = QFormLayout(param_group)
        self.param_inputs = {}
        for param, value in DEFAULT_PARAMS.items():
            input_field = QLineEdit(str(value))
            input_field.setObjectName(param)
            param_layout.addRow(QLabel(f"{param}:"), input_field)
            self.param_inputs[param] = input_field
        layout.addWidget(param_group)

        # buttons
        button_layout = QHBoxLayout()
        self.run_button = QPushButton("Run Simulation")
        self.run_button.clicked.connect(self.run_simulation)
        button_layout.addWidget(self.run_button)

        self.stop_button = QPushButton("Stop Simulation")
        self.stop_button.clicked.connect(self.stop_simulation)
        self.stop_button.setDisabled(True)
        button_layout.addWidget(self.stop_button)

        self.reset_button = QPushButton("Reset Defaults")
        self.reset_button.clicked.connect(self.reset_defaults)
        button_layout.addWidget(self.reset_button)

        self.export_plot_button = QPushButton("Export Plot")
        self.export_plot_button.clicked.connect(self.export_plot)
        self.export_plot_button.setDisabled(True)
        button_layout.addWidget(self.export_plot_button)

        self.export_data_button = QPushButton("Export Data")
        self.export_data_button.clicked.connect(self.export_data)
        self.export_data_button.setDisabled(True)
        button_layout.addWidget(self.export_data_button)

        layout.addLayout(button_layout)

        # status/progress
        status_layout = QGridLayout()
        self.status_label = QLabel("Ready")
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        status_layout.addWidget(QLabel("Status:"), 0, 0)
        status_layout.addWidget(self.status_label, 0, 1)
        status_layout.addWidget(self.progress_bar, 0, 2)
        layout.addLayout(status_layout)

        # canvas for plots
        self.canvas = FigureCanvas(plt.figure(figsize=(14, 12)))
        self.canvas.setMinimumHeight(500)
        layout.addWidget(self.canvas)

        # give the plot area most of the vertical space
        layout.setStretch(0, 0)
        layout.setStretch(1, 0)
        layout.setStretch(2, 0)
        layout.setStretch(3, 1)

    def parse_params(self):
        params = {}
        for param, input_field in self.param_inputs.items():
            value = input_field.text().strip()
            if value == "":
                raise ValueError(f"Parameter '{param}' is empty.")
            if param in ["t_points", "epochs", "batch_size", "lstm_dim", "window_size", "seed"]:
                params[param] = int(value)
            else:
                params[param] = float(value)

        # basic validation
        if not (0.0 < params["split_ratio"] < 1.0):
            raise ValueError("split_ratio must be between 0 and 1.")
        if not (0.0 < params["keep_rate"] <= 1.0):
            raise ValueError("keep_rate must be in (0, 1].")
        if not (0.0 < params["val_split"] < 1.0):
            raise ValueError("val_split must be between 0 and 1.")
        if params["window_size"] < 2:
            raise ValueError("window_size must be at least 2.")
        if params["t_points"] <= params["window_size"] + 2:
            raise ValueError("t_points must be larger than window_size + 2.")
        if params["epochs"] < 1:
            raise ValueError("epochs must be at least 1.")
        if params["batch_size"] < 1:
            raise ValueError("batch_size must be at least 1.")
        if params["t_end"] <= 0:
            raise ValueError("t_end must be positive.")

        return params

    def run_simulation(self):
        # disable run button and enable stop button
        self.run_button.setDisabled(True)
        self.stop_button.setDisabled(False)
        self.export_plot_button.setDisabled(True)
        self.export_data_button.setDisabled(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting...")

        try:
            params = self.parse_params()
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Parameters", str(exc))
            self.run_button.setDisabled(False)
            self.stop_button.setDisabled(True)
            self.status_label.setText("Ready")
            return

        # run simulation thread
        self.simulation_thread = SimulationThread(params)
        self.simulation_thread.progress_signal.connect(self.progress_bar.setValue)
        self.simulation_thread.status_signal.connect(self.status_label.setText)
        self.simulation_thread.result_signal.connect(self.update_plot)
        self.simulation_thread.finished.connect(self.on_thread_finished)
        self.simulation_thread.start()

    def on_thread_finished(self):
        # thread finished, re-enable run unless stopped
        if not self.simulation_thread or self.simulation_thread.stopped:
            self.status_label.setText("Stopped")
        self.run_button.setDisabled(False)
        self.stop_button.setDisabled(True)

    def stop_simulation(self):
        if self.simulation_thread:
            self.simulation_thread.stop()
            self.stop_button.setDisabled(True)
            self.status_label.setText("Stopping...")

    def reset_defaults(self):
        for param, value in DEFAULT_PARAMS.items():
            self.param_inputs[param].setText(str(value))

    def update_plot(self, results):
        if "error" in results:
            QMessageBox.critical(self, "Error", results["error"])
            return

        self.last_results = results
        self.export_plot_button.setDisabled(False)
        self.export_data_button.setDisabled(False)

        t = results["t"]
        split_idx = results["split_idx"]
        train_data = results["train_data"]
        test_data = results["test_data"]
        predicted = results["predicted"]

        # update plots
        fig = self.canvas.figure
        fig.clf()
        grid = fig.add_gridspec(3, 4, hspace=0.7, wspace=0.3)
        fig.subplots_adjust(top=0.92, bottom=0.08)

        t_train = t[:split_idx]
        t_test = t[split_idx:]

        # 2d plots with mse
        ax_x = fig.add_subplot(grid[0, :2])
        ax_x.plot(t_train, train_data[:, 0], label="Train", color="black")
        ax_x.plot(t_test, test_data[:, 0], label="Ground Truth", color="orange")
        ax_x.plot(t_test, predicted[:, 0], label="Prediction", linestyle="--", color="blue")
        ax_x.set_title(f"X-Axis (MSE: {results['mse'][0]:.5f})")
        ax_x.legend(loc="upper left")

        ax_y = fig.add_subplot(grid[1, :2])
        ax_y.plot(t_train, train_data[:, 1], label="Train", color="black")
        ax_y.plot(t_test, test_data[:, 1], label="Ground Truth", color="orange")
        ax_y.plot(t_test, predicted[:, 1], label="Prediction", linestyle="--", color="blue")
        ax_y.set_title(f"Y-Axis (MSE: {results['mse'][1]:.5f})")
        ax_y.legend(loc="upper left")

        ax_z = fig.add_subplot(grid[2, :2])
        ax_z.plot(t_train, train_data[:, 2], label="Train", color="black")
        ax_z.plot(t_test, test_data[:, 2], label="Ground Truth", color="orange")
        ax_z.plot(t_test, predicted[:, 2], label="Prediction", linestyle="--", color="blue")
        ax_z.set_title(f"Z-Axis (MSE: {results['mse'][2]:.5f})")
        ax_z.legend(loc="upper left")

        # 3d plot with combined mse
        ax_3d = fig.add_subplot(grid[:, 2:], projection="3d")
        ax_3d.plot(train_data[:, 0], train_data[:, 1], train_data[:, 2],
                   label="Train", color="black")
        ax_3d.plot(test_data[:, 0], test_data[:, 1], test_data[:, 2],
                   label="Ground Truth", color="orange")
        ax_3d.plot(predicted[:, 0], predicted[:, 1], predicted[:, 2],
                   label="Prediction", color="blue")
        ax_3d.set_title(f"3D Plot (Combined MSE: {results['combined_mse']:.5f})")
        ax_3d.legend(loc="upper left")

        self.canvas.draw()

    def export_plot(self):
        if not self.last_results:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Plot", "rossler_plot.png", "PNG Image (*.png)"
        )
        if not file_path:
            return
        self.canvas.figure.savefig(file_path, dpi=200)
        QMessageBox.information(self, "Export Plot", f"Plot saved to:\n{file_path}")

    def export_data(self):
        if not self.last_results:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Data", "rossler_data.csv", "CSV Files (*.csv)"
        )
        if not file_path:
            return

        t = self.last_results["t"]
        split_idx = self.last_results["split_idx"]
        train_data = self.last_results["train_data"]
        test_data = self.last_results["test_data"]
        predicted = self.last_results["predicted"]

        total_len = len(t)
        pred_full = np.full((total_len, 3), np.nan)
        pred_full[split_idx:] = predicted

        data_full = np.vstack([train_data, test_data])
        out = np.column_stack([t, data_full, pred_full])
        header = "t,x,y,z,pred_x,pred_y,pred_z"
        np.savetxt(file_path, out, delimiter=",", header=header, comments="")
        QMessageBox.information(self, "Export Data", f"Data saved to:\n{file_path}")


# run application
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RosslerApp()
    window.show()
    sys.exit(app.exec())
