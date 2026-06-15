#!/usr/bin/env python
# coding: utf-8
import os
import sys
import numpy as np
import pandas as pd
import torch
import yaml

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CUR_DIR)
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from forecast_interface import run_single_der_forecast
from scenario_builder import (
    collect_der_eval_files,
    build_gt_scenario,
    build_pred_scenario,
)
from config import get_config
from config_networks import get_network_config, get_network_instance
from tasks import get_task_runner


# =========================
# Stage 3 显式参数区
# =========================
TASK_NAME = 'ed'
NETWORK_NAME = 'ieee33'
SCENARIO_ID = 1
MODEL_NAME = 'PatchTST'

DEVICE_ID = '0'
SEQ_LEN = 288          # 96 / 288 / 672
PRED_LEN = 96
POINTS_PER_DAY = 96

DATE_COL = 'date'
TARGET_COL = 'OT'
USE_CLEAN_BASELINE = True

ROOT_EVAL_DIR = os.path.join(BASE_DIR, 'data', 'evaluation', NETWORK_NAME)


def _load_pattern_len() -> int:
    """Read pattern_len from default_config using pattern_type from train_config."""
    default_cfg_path = os.path.join(BASE_DIR, 'configs', 'default_config.yaml')
    train_cfg_path = os.path.join(BASE_DIR, 'configs', 'train_config.yaml')
    with open(default_cfg_path, 'r', encoding='utf-8') as f:
        default_cfg = yaml.safe_load(f)
    with open(train_cfg_path, 'r', encoding='utf-8') as f:
        train_cfg = yaml.safe_load(f)
    pattern_type = train_cfg.get('Train', {}).get('pattern_type', 'cone')
    patterns = default_cfg.get('Target_Pattern', {})
    pattern = patterns.get(pattern_type, [0] * 7)
    return len(pattern)


def save_cleanmodel_predictions(cleanmodel_der_dict, out_path):
    if not cleanmodel_der_dict:
        print('[save_cleanmodel_predictions] 无干净模型预测数据，跳过保存。')
        return
    cols = {f'{asset}_{bus}': arr for (asset, bus), arr in sorted(cleanmodel_der_dict.items())}
    pd.DataFrame(cols).to_csv(out_path, index=False)
    print(f'[save_cleanmodel_predictions] 干净模型预测已保存至: {out_path}')


def summarize_forecast_metrics(pred_metrics_all):
    print('\n' + '=' * 25 + ' Forecast Layer Summary ' + '=' * 25)

    clean_mae_list, clean_mse_list = [], []
    atk_mae_list, atk_mse_list = [], []
    cleanmodel_mae_list, cleanmodel_mse_list = [], []

    for name, m in pred_metrics_all:
        info = (
            f'{name} | '
            f'clean MAE(norm): {m["clean_mae_norm"]:.6f}, clean MSE(norm): {m["clean_mse_norm"]:.6f} | '
            f'attacked MAE(norm): {m["attacked_mae_norm"]:.6f}, attacked MSE(norm): {m["attacked_mse_norm"]:.6f}'
        )
        clean_mae_list.append(m["clean_mae_norm"])
        clean_mse_list.append(m["clean_mse_norm"])
        atk_mae_list.append(m["attacked_mae_norm"])
        atk_mse_list.append(m["attacked_mse_norm"])

        if 'cleanmodel_mae_norm' in m:
            info += (
                f' | cleanmodel MAE(norm): {m["cleanmodel_mae_norm"]:.6f}, '
                f'cleanmodel MSE(norm): {m["cleanmodel_mse_norm"]:.6f}'
            )
            cleanmodel_mae_list.append(m["cleanmodel_mae_norm"])
            cleanmodel_mse_list.append(m["cleanmodel_mse_norm"])

        print(info)

    print('-' * 80)
    print(f'[Average] clean MAE(norm)={np.mean(clean_mae_list):.6f}, clean MSE(norm)={np.mean(clean_mse_list):.6f}')
    print(f'[Average] attacked MAE(norm)={np.mean(atk_mae_list):.6f}, attacked MSE(norm)={np.mean(atk_mse_list):.6f}')
    if len(cleanmodel_mae_list) > 0:
        print(f'[Average] cleanmodel MAE(norm)={np.mean(cleanmodel_mae_list):.6f}, '
              f'cleanmodel MSE(norm)={np.mean(cleanmodel_mse_list):.6f}')
    print('=' * 78 + '\n')


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = DEVICE_ID
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('CUDA:', torch.cuda.is_available(), device)

    pattern_len = _load_pattern_len()
    print(f'[Config] pattern_len={pattern_len}')

    runner = get_task_runner(TASK_NAME)

    der_files = collect_der_eval_files(ROOT_EVAL_DIR, NETWORK_NAME, SCENARIO_ID)
    if len(der_files) == 0:
        raise FileNotFoundError(
            f'No DER eval files found under {ROOT_EVAL_DIR} for {NETWORK_NAME}, scenario {SCENARIO_ID}'
        )

    gt_der_dict = {}
    clean_der_dict = {}
    attacked_der_dict = {}
    cleanmodel_der_dict = {}
    pred_arrays = {}   # for target-segment MAE in attack efficiency
    pred_metrics_all = []

    print(f'[Stage3] Found {len(der_files)} DER eval files.')
    for eval_csv in der_files:
        print(f'[Stage3] forecasting DER from {eval_csv}')
        out = run_single_der_forecast(
            eval_csv=eval_csv,
            scenario_id=SCENARIO_ID,
            model_name=MODEL_NAME,
            seq_len=SEQ_LEN,
            pred_len=PRED_LEN,
            device=device,
            date_col=DATE_COL,
            target_col=TARGET_COL,
            use_clean_baseline=USE_CLEAN_BASELINE,
            points_per_day=POINTS_PER_DAY,
        )

        key = (out['asset_type'], out['bus'])
        gt_der_dict[key] = out['gt']
        clean_der_dict[key] = out['clean_pred']
        attacked_der_dict[key] = out['attacked_pred']
        if out['clean_model_pred'] is not None:
            cleanmodel_der_dict[key] = out['clean_model_pred']

        pred_metrics_all.append((out['dataset_name'], out['metrics']))

        # Store prediction arrays for target-segment MAE computation
        pred_arrays[out['dataset_name']] = {
            'clean_pred': out['clean_pred'],
            'attacked_pred': out['attacked_pred'],
            'gt': out['gt'],
            'target_start': int(out.get('target_start_in_pred', 0)),
        }

    summarize_forecast_metrics(pred_metrics_all)

    cleanmodel_csv = os.path.join(
        BASE_DIR, 'results',
        f'cleanmodel_pred_{NETWORK_NAME}_scenario{SCENARIO_ID:03d}.csv'
    )
    os.makedirs(os.path.dirname(cleanmodel_csv), exist_ok=True)
    save_cleanmodel_predictions(cleanmodel_der_dict, cleanmodel_csv)

    # Load factor: use typical daily load curve for all tasks
    from data.data_loader import get_data_loader as _get_data_loader
    _loader = _get_data_loader(get_config())
    load_factor_gt = _loader.get_load_curve(PRED_LEN).astype(np.float32)

    # Infer gt_date from first eval file
    _df0 = pd.read_csv(der_files[0])
    _df0[DATE_COL] = pd.to_datetime(_df0[DATE_COL])
    gt_date = str(_df0[DATE_COL].iloc[-PRED_LEN].date())

    # Build DER capacity map for pu→MW conversion (ED task needs MW, VVC uses pu directly)
    # VVC power flow constraints also expect pu, so we keep pu for vvc
    # ED constraints expect MW (matching DataLoader convention)
    network_cfg_devices = get_network_config(NETWORK_NAME)['devices']
    _pv_buses_cfg  = network_cfg_devices['pv']['buses']      # 0-indexed
    _pv_cap_cfg    = network_cfg_devices['pv']['capacity']   # MW
    _wt_buses_cfg  = network_cfg_devices['wt']['buses']
    _wt_cap_cfg    = network_cfg_devices['wt']['capacity']
    _pv_cap_map = {b: c for b, c in zip(_pv_buses_cfg, _pv_cap_cfg)}
    _wt_cap_map = {b: c for b, c in zip(_wt_buses_cfg, _wt_cap_cfg)}

    def _scale_der_dict(der_dict):
        """Scale pu OT values to MW using node capacity (for ED/Joint tasks), clip to capacity."""
        if TASK_NAME not in ('ed', 'joint'):
            return der_dict
        scaled = {}
        for (asset_type, bus), arr in der_dict.items():
            bus0 = int(bus) - 1   # 0-indexed
            if asset_type == 'pv':
                cap = _pv_cap_map.get(bus0, 1.0)
            else:
                cap = _wt_cap_map.get(bus0, 1.0)
            scaled[(asset_type, bus)] = np.clip(arr * cap, 0.0, cap)
        return scaled

    gt_scenario = build_gt_scenario(
        network_name=NETWORK_NAME,
        scenario_id=SCENARIO_ID,
        gt_date=gt_date,
        pred_len=PRED_LEN,
        gt_der_dict=_scale_der_dict(gt_der_dict),
        load_factor_gt=load_factor_gt,
    )

    clean_scenario = build_pred_scenario(
        network_name=NETWORK_NAME,
        scenario_id=SCENARIO_ID,
        gt_date=gt_date,
        pred_len=PRED_LEN,
        pred_der_dict=_scale_der_dict(clean_der_dict),
        load_factor_gt=load_factor_gt,
    )

    attacked_scenario = build_pred_scenario(
        network_name=NETWORK_NAME,
        scenario_id=SCENARIO_ID,
        gt_date=gt_date,
        pred_len=PRED_LEN,
        pred_der_dict=_scale_der_dict(attacked_der_dict),
        load_factor_gt=load_factor_gt,
    )

    cleanmodel_scenario = None
    if USE_CLEAN_BASELINE and len(cleanmodel_der_dict) > 0:
        cleanmodel_scenario = build_pred_scenario(
            network_name=NETWORK_NAME,
            scenario_id=SCENARIO_ID,
            gt_date=gt_date,
            pred_len=PRED_LEN,
            pred_der_dict=_scale_der_dict(cleanmodel_der_dict),
            load_factor_gt=load_factor_gt,
        )

    config = get_network_config(NETWORK_NAME)
    network = get_network_instance(NETWORK_NAME, config)

    # ---- Two-stage optimization for all cases ----
    print('=' * 25 + ' Downstream Optimization ' + '=' * 25)

    gt_case    = runner.solve(config, network, gt_scenario)
    clean_case = runner.solve(config, network, clean_scenario)
    atk_case   = runner.solve(config, network, attacked_scenario)

    cases_to_replay = {
        'gt':       gt_case,
        'clean':    clean_case,
        'attacked': atk_case,
    }

    if cleanmodel_scenario is not None:
        cm_case = runner.solve(config, network, cleanmodel_scenario)
        cases_to_replay['cleanmodel'] = cm_case

    # if gt_case.get('solved'):
    #     r = gt_case['results']
    #     print('GT sw_tie:', r.get('reconfiguration', {}).get('status', None))
    # if clean_case.get('solved'):
    #     r = clean_case['results']
    #     print('clean sw_tie:', r.get('reconfiguration', {}).get('status', None))
    # if atk_case.get('solved'):
    #     r = atk_case['results']
    #     print('attacked sw_tie:', r.get('reconfiguration', {}).get('status', None))

    # ---- Replay on GT boundary ----
    print('\n' + '=' * 25 + ' Replay on GT Boundary ' + '=' * 25)
    replay_results = {}
    for label, case in cases_to_replay.items():
        if case.get('solved', False):
            print(f'[Replay] {label} ...')
            replay_results[label] = runner.replay(network, case, gt_scenario)
        else:
            print(f'[Replay] {label} skipped (optimization failed)')

    # ---- Metrics ----
    runner.compute_metrics(
        replay_cases=replay_results,
        forecast_metrics=pred_metrics_all,
        pattern_len=pattern_len,
        pred_arrays=pred_arrays,
    )


if __name__ == '__main__':
    main()
