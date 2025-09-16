import numpy as np
import joblib
import argparse
import os
import pandas as pd
import tensorflow as tf


def load_last_window_for_drug(filepath, drug_name, window_size, preprocess_dir='processed'):
    # Load original data to fetch last rows for this drug
    df = pd.read_excel(filepath, sheet_name=0)
    df = df[df['Drug'] == drug_name].copy()
    if df.empty:
        raise ValueError(f"No rows found for drug {drug_name}")

    # Reset index to align with numpy arrays
    df = df.reset_index(drop=True)

    # same preprocessing as preprocess script
    df['Restocking_Strategy'] = df['Restocking_Strategy'].fillna('Unknown')
    drug_le = joblib.load(os.path.join(preprocess_dir, 'drug_label_encoder.joblib'))
    restock_ohe = joblib.load(os.path.join(preprocess_dir, 'restock_ohe.joblib'))
    demand_scaler = joblib.load(os.path.join(preprocess_dir, 'demand_scaler.joblib'))
    opt_scaler = joblib.load(os.path.join(preprocess_dir, 'opt_scaler.joblib'))

    # Ensure order: if Date exists, sort
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)

    # Scale numerical features
    df['demand_scaled'] = demand_scaler.transform(df[['Demand_Forecast']])
    df['opt_scaled'] = opt_scaler.transform(df[['Optimal_Stock_Level']])

    # One-hot encode restocking strategy
    restock_arr = restock_ohe.transform(df[['Restocking_Strategy']])

    feats = []
    for idx, row in df.iterrows():
        f = [row['demand_scaled'], row['opt_scaled']]
        f.extend(restock_arr[idx].tolist())  # now aligned correctly
        feats.append(f)

    feats = np.vstack(feats)

    if len(feats) < window_size:
        raise ValueError("Not enough history for this drug to build a window.")

    last_window = feats[-window_size:]
    return last_window.reshape(1, last_window.shape[0], last_window.shape[1]), demand_scaler


def main(filepath, drug_name, window_size=10, model_path='models/final_model.h5'):
    # Load model with custom objects (needed for old HDF5 format)
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "mse": tf.keras.losses.MeanSquaredError(),
            "mae": tf.keras.losses.MeanAbsoluteError(),
            "mape": tf.keras.losses.MeanAbsolutePercentageError(),
        }
    )

    # Prepare last input window
    X_win, demand_scaler = load_last_window_for_drug(filepath, drug_name, window_size)

    # Predict
    pred_scaled = model.predict(X_win)
    pred = demand_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()[0]
    print(f"Predicted next demand for '{drug_name}': {pred:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', default='data/Pharmaceutical_Supply_Chain_Optimization.xlsx')
    parser.add_argument('--drug', required=True)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--model', default='models/final_model.h5')
    args = parser.parse_args()
    main(args.file, args.drug, args.window, args.model)
