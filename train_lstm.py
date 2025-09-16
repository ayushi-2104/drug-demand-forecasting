# train_lstm.py
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import argparse
import math
import datetime

def build_model(input_shape):
    """Builds and compiles the LSTM model."""
    model = Sequential()
    model.add(LSTM(128, activation='tanh', return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(64, activation='tanh'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))  # Forecast demand
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def plot_history(history, model_dir):
    """Plots training vs validation curves."""
    plt.figure(figsize=(12, 5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label="Train Loss")
    plt.plot(history.history['val_loss'], label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.title("Training vs Validation Loss")

    # MAE plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label="Train MAE")
    plt.plot(history.history['val_mae'], label="Val MAE")
    plt.xlabel("Epochs")
    plt.ylabel("MAE")
    plt.legend()
    plt.title("Training vs Validation MAE")

    # Save plot
    plot_path = os.path.join(model_dir, "training_curves.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"📊 Saved training curves to {plot_path}")

def main(processed_dir='processed', model_dir='models', epochs=30, batch_size=128):
    # Ensure model directory exists
    os.makedirs(model_dir, exist_ok=True)

    # Load processed data
    X = np.load(os.path.join(processed_dir, 'X.npy'))
    y = np.load(os.path.join(processed_dir, 'y.npy'))
    print("Loaded dataset shapes:", "X =", X.shape, "y =", y.shape)

    # Shuffle and split
    idx = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(idx)
    X = X[idx]
    y = y[idx]

    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Build model
    model = build_model((X.shape[1], X.shape[2]))

    # Callbacks
    ckpt_path = os.path.join(model_dir, 'best_model.h5')
    log_dir = os.path.join("logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
        ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True),
        TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]

    # Train model
    print("🚀 Training started...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Save final model
    final_model_path = os.path.join(model_dir, 'final_model.h5')
    model.save(final_model_path)
    print(f"✅ Model saved to {final_model_path}")

    # Save training curves
    plot_history(history, model_dir)

    # Load demand scaler for inverse scaling
    demand_scaler = joblib.load(os.path.join(processed_dir, 'demand_scaler.joblib'))

    # Evaluate model
    preds = model.predict(X_val)
    preds_inv = demand_scaler.inverse_transform(preds.reshape(-1, 1)).ravel()
    y_val_inv = demand_scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()

    mae = mean_absolute_error(y_val_inv, preds_inv)
    rmse = math.sqrt(mean_squared_error(y_val_inv, preds_inv))
    mape = np.mean(np.abs((y_val_inv - preds_inv) / (y_val_inv + 1e-8))) * 100

    print(f"📈 Evaluation Metrics -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")

    # Save evaluation summary
    with open(os.path.join(model_dir, 'eval.txt'), 'w') as f:
        f.write(f"MAE: {mae}\nRMSE: {rmse}\nMAPE: {mape}\n")
    print(f"📑 Saved evaluation results to {os.path.join(model_dir, 'eval.txt')}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed', default='processed')
    parser.add_argument('--modeldir', default='models')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    main(args.processed, args.modeldir, args.epochs, args.batch)
