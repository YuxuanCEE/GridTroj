import os
import glob
import numpy as np
import pandas as pd


def collect_der_eval_files(eval_dir, network_name, scenario_id):
    """
    匹配:
        data/evaluation/ieee33/ieee33_wind_22_scenario_1.csv
        data/evaluation/ieee33/ieee33_pv_18_scenario_001.csv
    但排除:
        ieee33_scenario_1.csv
    """
    sid = int(scenario_id)
    patterns = [
        os.path.join(eval_dir, f'{network_name}_*_scenario_{sid}.csv'),
        os.path.join(eval_dir, f'{network_name}_*_scenario_{sid:02d}.csv'),
        os.path.join(eval_dir, f'{network_name}_*_scenario_{sid:03d}.csv'),
    ]

    files = []
    for pattern in patterns:
        files.extend(glob.glob(pattern))

    exclude_names = {
        f'{network_name}_scenario_{sid}.csv',
        f'{network_name}_scenario_{sid:02d}.csv',
        f'{network_name}_scenario_{sid:03d}.csv',
    }
    files = [f for f in files if os.path.basename(f) not in exclude_names]

    files = sorted(set(files))
    return files



def load_load_factor_gt(csv_path, seq_len, pred_len, date_col='date', target_col='OT'):
    df = pd.read_csv(csv_path)
    if date_col not in df.columns:
        raise ValueError(f'{date_col} not found in {csv_path}')
    if target_col not in df.columns:
        raise ValueError(f'{target_col} not found in {csv_path}')

    df[date_col] = pd.to_datetime(df[date_col])

    values = df[target_col].values.astype(np.float32)
    ts = df[date_col]

    if len(values) < seq_len + pred_len:
        raise ValueError(f'Not enough length in {csv_path}: {len(values)} < {seq_len + pred_len}')

    gt = values[-pred_len:]
    gt_ts = ts.iloc[-pred_len:].reset_index(drop=True)
    gt_date = str(pd.to_datetime(gt_ts.iloc[0]).date())

    return gt, gt_ts, gt_date


def build_gt_scenario(network_name, scenario_id, gt_date, pred_len, gt_der_dict, load_factor_gt):
    scenario = {
        "filename": network_name,
        "scenario_id": scenario_id,
        "date": gt_date,
        "n_periods": pred_len,
        "pv": {},
        "wt": {},
        "load_factor": load_factor_gt.astype(np.float32),
    }

    for (asset_type, bus), arr in gt_der_dict.items():
        if asset_type == 'pv':
            scenario['pv'][int(bus) - 1] = arr.astype(np.float32)
        elif asset_type == 'wt':
            scenario['wt'][int(bus) - 1] = arr.astype(np.float32)
        else:
            raise ValueError(f'Unknown asset_type: {asset_type}')

    return scenario


def build_pred_scenario(network_name, scenario_id, gt_date, pred_len, pred_der_dict, load_factor_gt):
    scenario = {
        "filename": network_name,
        "scenario_id": int(scenario_id),
        "date": gt_date,
        "n_periods": pred_len,
        "pv": {},
        "wt": {},
        "load_factor": load_factor_gt.astype(np.float32),
    }

    for (asset_type, bus), arr in pred_der_dict.items():
        if asset_type == 'pv':
            scenario['pv'][int(bus) - 1] = arr.astype(np.float32)
        elif asset_type == 'wt':
            scenario['wt'][int(bus) - 1] = arr.astype(np.float32)
        else:
            raise ValueError(f'Unknown asset_type: {asset_type}')

    return scenario

