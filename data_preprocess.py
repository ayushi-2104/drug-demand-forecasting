# data_preprocess.py
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
import joblib
from tqdm import tqdm

def build_sequences(features_arr, target_arr, window_size):
    X, y = [], []
    for i in range(len(features_arr) - window_size):
        X.append(features_arr[i:i+window_size])
        y.append(target_arr[i+window_size])
    return np.array(X), np.array(y)

def main(filepath, outdir, window_size=10):
    os.makedirs(outdir, exist_ok=True)
    print("📂 Loading", filepath)
    df = pd.read_excel(filepath, sheet_name=0)

    # --- Basic cleaning ---
    df = df.dropna(subset=['Demand_Forecast'])  # target must exist
    df['Restocking_Strategy'] = df['Restocking_Strategy'].fillna('Unknown')
    df['Optimal_Stock_Level'] = df['Optimal_Stock_Level'].ffill()

    # --- Sort by Date if present ---
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')

    # --- Label encode Drug ---
    drug_le = LabelEncoder()
    df['Drug_ID'] = drug_le.fit_transform(df['Drug'].astype(str))
    joblib.dump(drug_le, os.path.join(outdir, 'drug_label_encoder.joblib'))

    # --- One-hot encode Restocking_Strategy ---
    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')  # sklearn >=1.2
    except TypeError:
        ohe = OneHotEncoder(sparse=False, handle_unknown='ignore')         # sklearn <1.2

    restock_ohe = ohe.fit_transform(df[['Restocking_Strategy']])
    joblib.dump(ohe, os.path.join(outdir, 'restock_ohe.joblib'))
    restock_cols = ['restock_' + str(i) for i in range(restock_ohe.shape[1])]

    # --- Scale numeric columns separately ---
    demand_scaler = MinMaxScaler()
    opt_scaler = MinMaxScaler()
    df['demand_scaled'] = demand_scaler.fit_transform(df[['Demand_Forecast']])
    df['opt_scaled'] = opt_scaler.fit_transform(df[['Optimal_Stock_Level']])
    joblib.dump(demand_scaler, os.path.join(outdir, 'demand_scaler.joblib'))
    joblib.dump(opt_scaler, os.path.join(outdir, 'opt_scaler.joblib'))

    # --- Build feature matrix ---
    feat_list = []
    for pos, (_, row) in enumerate(df.iterrows()):   # ✅ use enumerate
        feat = [row['demand_scaled'], row['opt_scaled']]
        feat.extend(restock_ohe[pos].tolist())       # ✅ safe positional index
        feat_list.append(feat)
    features = np.vstack(feat_list)
    target = df['demand_scaled'].values

    # --- Create sequences grouped by Drug ---
    X_all, y_all = [], []
    print("⏳ Creating sequences per drug...")
    for drug_id in tqdm(df['Drug_ID'].unique()):
        idxs = df.index[df['Drug_ID'] == drug_id].tolist()
        if len(idxs) <= window_size:
            continue
        group_feats = features[idxs]
        group_target = target[idxs]
        Xg, yg = build_sequences(group_feats, group_target, window_size)
        if len(Xg):
            X_all.append(Xg)
            y_all.append(yg)

    if len(X_all) == 0:
        raise RuntimeError(
            f"No sequences created. Try a smaller window_size (currently {window_size}) "
            f"or check your data (per-drug sequence length may be too short)."
        )

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)

    print("✅ Shapes: X =", X.shape, "| y =", y.shape)
    np.save(os.path.join(outdir, 'X.npy'), X)
    np.save(os.path.join(outdir, 'y.npy'), y)
    print("📦 Saved X.npy, y.npy and scalers/encoders to", outdir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', default='data/Pharmaceutical_Supply_Chain_Optimization.xlsx')
    parser.add_argument('--outdir', default='processed')
    parser.add_argument('--window', type=int, default=10)
    args = parser.parse_args()
    main(args.file, args.outdir, args.window)
