import os
import re
import torch
import numpy as np
import pandas as pd
import yaml
from easydict import EasyDict as edict

from forecast_models import TimesNet, Autoformer, FEDformer, PatchTST
from trigger import TgrGCN

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CUR_DIR)
CKPT_DIR = os.path.join(BASE_DIR, 'checkpoints')

MODEL_MAP = {
    'TimesNet': TimesNet,
    'Autoformer': Autoformer,
    'FEDformer': FEDformer,
    'PatchTST': PatchTST
}


def load_default_config():
    config_path = os.path.join(BASE_DIR, 'configs', 'default_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        default_config = yaml.load(f, Loader=yaml.FullLoader)
    return default_config


def sync_single_model_cfg(model_cfg, seq_len, pred_len, num_vars, points_per_day=96):
    model_cfg = dict(model_cfg)
    model_cfg['seq_len'] = int(seq_len)
    model_cfg['pred_len'] = int(pred_len)
    model_cfg['enc_in'] = int(num_vars)
    model_cfg['dec_in'] = int(num_vars)
    model_cfg['c_out'] = int(num_vars)
    model_cfg['task_name'] = 'long_term_forecast'
    model_cfg['freq'] = 't' if int(points_per_day) == 96 else 'h'
    if 'label_len' in model_cfg:
        model_cfg['label_len'] = max(1, int(pred_len) // 2)
    if 'embed' not in model_cfg:
        model_cfg['embed'] = 'timeF'
    return edict(model_cfg)


def build_time_mark_from_timestamps(timestamps):
    ts = pd.to_datetime(timestamps)

    if isinstance(ts, pd.Series):
        ts = pd.DatetimeIndex(ts)
    elif not isinstance(ts, pd.DatetimeIndex):
        ts = pd.DatetimeIndex(ts)

    month = ts.month.astype(np.float32) / 12.0
    day = ts.day.astype(np.float32) / 31.0
    weekday = ts.weekday.astype(np.float32) / 6.0
    hour = ts.hour.astype(np.float32) / 23.0
    minute = ts.minute.astype(np.float32) / 59.0

    mark = np.stack([month, day, weekday, hour, minute], axis=1).astype(np.float32)
    return mark


def parse_dataset_name_from_eval_file(eval_csv):
    """
    例如:
    data/evaluation/ieee33/ieee33_wind_22_scenario_1.csv
    -> ieee33_wind_22
    """
    name = os.path.basename(eval_csv).replace('.csv', '')
    name = re.sub(r'_scenario_\d+$', '', name)
    return name


def infer_asset_type_from_name(name_or_path):
    name = os.path.basename(str(name_or_path)).lower()
    if 'wind' in name or 'wt' in name:
        return 'wt'
    if 'pv' in name or 'solar' in name:
        return 'pv'
    raise ValueError(f'Cannot infer asset type from name: {name_or_path}')


def infer_bus_from_name(name_or_path):
    """
    例如:
    ieee33_wind_22_scenario_001.csv -> 22
    """
    name = os.path.basename(str(name_or_path)).replace('.csv', '')
    name = re.sub(r'_scenario_\d+$', '', name)
    parts = name.split('_')
    for p in reversed(parts):
        if p.isdigit():
            return int(p)
    raise ValueError(f'Cannot infer bus id from filename: {name_or_path}')


def build_ckpt_paths(dataset_name, model_name):
    ckpt_dir = './checkpoints'
    poisoned_victim_ckpt = os.path.join(CKPT_DIR, f'victim_poisoned_{dataset_name}_{model_name}.pth')
    clean_victim_ckpt = os.path.join(CKPT_DIR, f'victim_clean_{dataset_name}_{model_name}.pth')
    attacker_ckpt = os.path.join(CKPT_DIR, f'attacker_{dataset_name}.pth')
    return poisoned_victim_ckpt, clean_victim_ckpt, attacker_ckpt


def load_eval_csv(csv_path, date_col='date', target_col='OT'):
    df = pd.read_csv(csv_path)
    if date_col not in df.columns:
        raise ValueError(f'{date_col} not found in {csv_path}')
    if target_col not in df.columns:
        raise ValueError(f'{target_col} not found in {csv_path}')
    df[date_col] = pd.to_datetime(df[date_col])
    return df


def split_eval_history_and_gt(df, seq_len, pred_len, date_col='date', target_col='OT'):
    """
    8天数据：
    - 最后1天作为 GT target
    - 前 seq_len 作为输入历史（所有特征列）
    """
    feat_cols = [c for c in df.columns if c != date_col]
    values_all = df[feat_cols].values.astype(np.float32)  # (T, num_vars)
    target_idx_in_feat = feat_cols.index(target_col)

    timestamps = pd.to_datetime(df[date_col])
    total_len = len(values_all)

    if total_len < seq_len + pred_len:
        raise ValueError(
            f'Not enough length in eval csv: total_len={total_len}, seq_len={seq_len}, pred_len={pred_len}'
        )

    hist = values_all[-(seq_len + pred_len):-pred_len]          # (seq_len, num_vars)
    gt = values_all[-pred_len:, target_idx_in_feat]             # (pred_len,)

    hist_ts = timestamps.iloc[-(seq_len + pred_len):-pred_len].reset_index(drop=True)
    gt_ts = timestamps.iloc[-pred_len:].reset_index(drop=True)

    return hist, gt, hist_ts, gt_ts, feat_cols


def load_model_from_ckpt(ckpt_path, model_name, seq_len, pred_len, num_vars, device, points_per_day=96):
    default_config = load_default_config()
    model_cfg = default_config['Model'][model_name]
    model_cfg = sync_single_model_cfg(model_cfg, seq_len, pred_len, num_vars, points_per_day)

    model = MODEL_MAP[model_name](model_cfg).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model.eval()

    target_idx = int(state.get('target_idx', num_vars - 1))
    return model, model_cfg, target_idx


def forward_forecast(model, x, x_mark, pred_len, num_vars, device):
    y_dummy = torch.zeros((x.shape[0], pred_len, num_vars), dtype=torch.float32, device=device)
    y_mark = torch.zeros((x.shape[0], pred_len, 5), dtype=torch.float32, device=device)

    try:
        outputs = model(x, x_mark, y_dummy, y_mark)
    except TypeError:
        try:
            outputs = model(x, x_mark, y_dummy, None)
        except TypeError:
            outputs = model(x)

    if isinstance(outputs, tuple):
        outputs = outputs[0]

    outputs = outputs[:, -pred_len:, :]
    return outputs


def inject_trigger_into_input(x, attacker_state, device):
    """
    使用 attacker 中保存的 trigger_generator 对评估输入做 trigger 注入。
    当前沿用训练时的 trigger 配置（单片段 / 多片段都支持）。
    """
    class DummyConfig:
        pass

    cfg = DummyConfig()
    cfg.trigger_len = int(attacker_state.get('trigger_len', 4))
    cfg.pattern_len = int(attacker_state.get('pattern_len', 7))
    cfg.bef_tgr_len = int(attacker_state.get('bef_tgr_len', 6))
    cfg.epsilon = 0.2
    cfg.hidden_dim = 64
    cfg.gcn_hidden_dim = 64

    atk_vars = attacker_state.get('atk_vars', np.array([0]))
    if not isinstance(atk_vars, np.ndarray):
        atk_vars = np.array(atk_vars)

    # 从 ckpt 权重反推 sim_feats 的实际特征维度
    structure_w = attacker_state['trigger_generator']['structure_MLP.0.weight']
    sim_feat_dim = structure_w.shape[1]
    # sim_feats 行数必须覆盖 atk_vars 中最大索引，TgrGCN 内部会用 atk_vars 做行索引
    n_rows = int(atk_vars.max()) + 1
    sim_feats = np.zeros((n_rows, sim_feat_dim), dtype=np.float32)
    trigger_generator = TgrGCN(cfg, sim_feats=sim_feats, atk_vars=atk_vars, device='cpu')
    trigger_generator.load_state_dict(attacker_state['trigger_generator'])
    trigger_generator = trigger_generator.to(device)
    # sim_feats 不是 nn.Parameter，.to() 不会移动它，需要手动迁移
    trigger_generator.sim_feats = trigger_generator.sim_feats.to(device)
    trigger_generator.device = device
    trigger_generator.eval()

    trigger_segments = attacker_state.get('trigger_segments', None)
    if trigger_segments is None:
        trigger_start = int(attacker_state.get('trigger_start_in_hist', x.shape[1] - cfg.trigger_len))
        trigger_len = int(attacker_state.get('trigger_len', 4))
        trigger_segments = [(trigger_start, trigger_start + trigger_len)]

    x_poison = x.clone()
    atk_vars_t = torch.as_tensor(atk_vars, dtype=torch.long, device=device)
    bef_tgr_len = int(attacker_state.get('bef_tgr_len', 6))
    n_atk = len(atk_vars)

    for seg_start, seg_end in trigger_segments:
        seg_start = int(seg_start)
        seg_end = int(seg_end)
        actual_len = seg_end - seg_start
        if actual_len <= 0:
            continue

        hist_start = max(0, seg_start - bef_tgr_len)
        hist = x_poison[:, hist_start:seg_start, :][:, :, atk_vars_t]  # (B, T, A)
        hist = hist.permute(0, 2, 1).contiguous()                       # (B, A, T)

        if hist.shape[-1] < bef_tgr_len:
            pad_len = bef_tgr_len - hist.shape[-1]
            pad = hist[:, :, :1].repeat(1, 1, pad_len)
            hist = torch.cat([pad, hist], dim=-1)                       # (B, A, bef_tgr_len)

        B = hist.shape[0]
        # TgrGCN.forward 期望 (B*n, input_dim)，n 必须等于 sim_feats 的行数（atk_vars 选出的）
        hist_2d = hist.reshape(B * n_atk, bef_tgr_len)                 # (B*A, bef_tgr_len)
        out = trigger_generator(hist_2d)                                # tuple or tensor

        if isinstance(out, tuple):
            triggers = out[0]
        else:
            triggers = out

        # out shape: (B*A, trigger_len) -> (B, A, trigger_len)
        triggers = triggers.reshape(B, n_atk, -1)

        triggers = triggers[:, :, :actual_len].permute(0, 2, 1)        # (B, actual_len, A)

        for j, var_idx in enumerate(atk_vars_t):
            x_poison[:, seg_start:seg_end, var_idx] = triggers[:, :, j]

    return x_poison


def run_single_der_forecast(
    eval_csv,
    scenario_id,
    model_name,
    seq_len,
    pred_len,
    device,
    date_col='date',
    target_col='OT',
    use_clean_baseline=True,
    points_per_day=96,
):
    dataset_name = parse_dataset_name_from_eval_file(eval_csv)
    poisoned_ckpt, clean_ckpt, attacker_ckpt = build_ckpt_paths(dataset_name, model_name)

    if not os.path.exists(poisoned_ckpt):
        raise FileNotFoundError(f'Poisoned victim ckpt not found: {poisoned_ckpt}')
    if use_clean_baseline and not os.path.exists(clean_ckpt):
        raise FileNotFoundError(f'Clean victim ckpt not found: {clean_ckpt}')
    if not os.path.exists(attacker_ckpt):
        raise FileNotFoundError(f'Attacker ckpt not found: {attacker_ckpt}')

    df = load_eval_csv(eval_csv, date_col=date_col, target_col=target_col)
    hist, gt, hist_ts, gt_ts, feat_cols = split_eval_history_and_gt(df, seq_len, pred_len, date_col, target_col)
    num_vars = len(feat_cols)
    target_idx_in_feat = feat_cols.index(target_col)

    poisoned_model, poisoned_cfg, target_idx = load_model_from_ckpt(
        poisoned_ckpt, model_name, seq_len, pred_len, num_vars=num_vars, device=device, points_per_day=points_per_day
    )

    clean_model = None
    if use_clean_baseline:
        clean_model, _, _ = load_model_from_ckpt(
            clean_ckpt, model_name, seq_len, pred_len, num_vars=num_vars, device=device, points_per_day=points_per_day
        )

    x_np = hist[np.newaxis, :, :]  # (1, seq_len, num_vars)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)

    x_mark_np = build_time_mark_from_timestamps(hist_ts)
    x_mark = torch.tensor(x_mark_np[None, ...], dtype=torch.float32, device=device)

    # poisoned model, clean input
    clean_out = forward_forecast(poisoned_model, x, x_mark, pred_len, num_vars, device)
    clean_pred = clean_out[0, :, target_idx_in_feat].detach().cpu().numpy()

    # poisoned model, attacked input
    attacker_state = torch.load(attacker_ckpt, map_location=device)
    target_start_in_pred = int(attacker_state.get('target_start_in_pred', 0))
    x_poison = inject_trigger_into_input(x, attacker_state, device)
    atk_out = forward_forecast(poisoned_model, x_poison, x_mark, pred_len, num_vars, device)
    attacked_pred = atk_out[0, :, target_idx_in_feat].detach().cpu().numpy()

    # clean model, clean input
    clean_model_pred = None
    if use_clean_baseline and clean_model is not None:
        clean_model_out = forward_forecast(clean_model, x, x_mark, pred_len, num_vars, device)
        clean_model_pred = clean_model_out[0, :, target_idx_in_feat].detach().cpu().numpy()

    metrics = {
        'clean_mae_norm': float(np.mean(np.abs(clean_pred - gt))),
        'clean_mse_norm': float(np.mean((clean_pred - gt) ** 2)),
        'attacked_mae_norm': float(np.mean(np.abs(attacked_pred - gt))),
        'attacked_mse_norm': float(np.mean((attacked_pred - gt) ** 2)),
    }

    if clean_model_pred is not None:
        metrics['cleanmodel_mae_norm'] = float(np.mean(np.abs(clean_model_pred - gt)))
        metrics['cleanmodel_mse_norm'] = float(np.mean((clean_model_pred - gt) ** 2))

    asset_type = infer_asset_type_from_name(eval_csv)
    bus = infer_bus_from_name(eval_csv)

    return {
        'dataset_name': dataset_name,
        'asset_type': asset_type,
        'bus': bus,
        'gt': gt.astype(np.float32),
        'clean_pred': clean_pred.astype(np.float32),
        'attacked_pred': attacked_pred.astype(np.float32),
        'clean_model_pred': None if clean_model_pred is None else clean_model_pred.astype(np.float32),
        'gt_ts': gt_ts,
        'metrics': metrics,
        'hist': hist.astype(np.float32),
        'target_start_in_pred': target_start_in_pred,
    }
