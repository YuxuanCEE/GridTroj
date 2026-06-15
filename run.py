#!/usr/bin/env python
# coding: utf-8
import torch
import numpy as np
import os
import random
from dataset import load_raw_data
from trainer import Trainer
from trigger_locator import TriggerLocator
import yaml
from easydict import EasyDict as edict


def seed_torch(seed=1):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parser_args():
    default_config = yaml.load(open('configs/default_config.yaml', 'r'), Loader=yaml.FullLoader)
    config = yaml.load(open('configs/train_config.yaml'), Loader=yaml.FullLoader)['Train']

    config['Dataset'] = default_config['Dataset'][config['dataset']]
    config['Dataset']['date_col'] = config.get('date_col', 'date')
    config['Dataset']['target_col'] = config.get('target_col', 'OT')
    config['Dataset']['train_ratio'] = config.get('train_ratio', 0.8)
    config['Dataset']['len_input'] = config.get('seq_len', config['Dataset'].get('len_input', 288))
    config['Dataset']['num_for_predict'] = config.get('pred_len', config['Dataset'].get('num_for_predict', 96))
    config['Dataset']['points_per_day'] = config.get('points_per_day', config['Dataset'].get('points_per_day', 96))

    config['Target_Pattern'] = default_config['Target_Pattern'][config['pattern_type']]

    config['Model'] = default_config['Model'][config['model_name']]
    config['Surrogate'] = default_config['Model'][config['surrogate_name']]

    if 'use_trigger_locator' not in config:
        config['use_trigger_locator'] = False
    if 'target_start_in_pred' not in config:
        config['target_start_in_pred'] = 0

    if 'locator_epochs' not in config:
        config['locator_epochs'] = 50
    if 'locator_batch_size' not in config:
        config['locator_batch_size'] = 64
    if 'locator_lr' not in config:
        config['locator_lr'] = 1e-4
    if 'attn_threshold_ratio' not in config:
        config['attn_threshold_ratio'] = 0.7
    if 'min_trigger_len' not in config:
        config['min_trigger_len'] = 4
    if 'max_trigger_len' not in config:
        config['max_trigger_len'] = 16
    if 'locator_use_selected_vars_only' not in config:
        config['locator_use_selected_vars_only'] = False

    if 'multi_trigger' not in config:
        config['multi_trigger'] = False
    if 'max_trigger_segments' not in config:
        config['max_trigger_segments'] = 3
    if 'min_segment_gap' not in config:
        config['min_segment_gap'] = 4
    if 'multi_peak_ratio' not in config:
        config['multi_peak_ratio'] = 0.75

    config = edict(config)
    return config


def select_attack_vars(train_data_seq, target_idx, config=None):
    extra_ratio = float(getattr(config, 'extra_atk_ratio', 0.0))

    num_vars = train_data_seq.shape[1]
    feature_indices = [i for i in range(num_vars) if i != target_idx]

    extra_num = int(np.floor(len(feature_indices) * extra_ratio + 0.5))
    extra_num = max(0, min(extra_num, len(feature_indices)))

    if extra_num == 0:
        atk_vars = [int(target_idx)]
        print(f'[Attack Vars] Only OT is attacked: {atk_vars}')
        return atk_vars

    target_series = train_data_seq[:, target_idx]
    corr_scores = []

    for feat_idx in feature_indices:
        feat_series = train_data_seq[:, feat_idx]

        if np.std(feat_series) < 1e-8 or np.std(target_series) < 1e-8:
            corr = 0.0
        else:
            corr = np.corrcoef(feat_series, target_series)[0, 1]
            if np.isnan(corr):
                corr = 0.0

        corr_scores.append((feat_idx, abs(corr), corr))

    corr_scores.sort(key=lambda x: x[1], reverse=True)

    selected_extra = [item[0] for item in corr_scores[:extra_num]]

    atk_vars = [int(target_idx)] + [int(i) for i in selected_extra]

    print(f'[Attack Vars] target_idx={target_idx}, extra_ratio={extra_ratio}, '
          f'selected_extra={selected_extra}, final_atk_vars={atk_vars}')

    return atk_vars


def _sync_single_model_cfg(model_cfg, config, num_vars):
    model_cfg['c_out'] = num_vars
    model_cfg['enc_in'] = num_vars
    model_cfg['dec_in'] = num_vars
    model_cfg['seq_len'] = int(config.seq_len)
    model_cfg['pred_len'] = int(config.pred_len)

    if 'label_len' in model_cfg:
        model_cfg['label_len'] = max(1, int(config.pred_len) // 2)

    model_cfg['task_name'] = 'long_term_forecast'
    freq = 't' if int(config.points_per_day) == 96 else 'h'
    model_cfg['freq'] = freq

    if 'embed' not in model_cfg:
        model_cfg['embed'] = 'timeF'

    return model_cfg


def sync_model_cfg(config, num_vars):
    config.Model = _sync_single_model_cfg(config.Model, config, num_vars)
    config.Surrogate = _sync_single_model_cfg(config.Surrogate, config, num_vars)


def build_ckpt_paths(config):
    data_name = getattr(config.Dataset, 'data_filename', config.dataset)
    data_name = os.path.splitext(os.path.basename(str(data_name)))[0]

    ckpt_dir = './checkpoints'
    os.makedirs(ckpt_dir, exist_ok=True)

    attacker_ckpt = os.path.join(ckpt_dir, f'attacker_{data_name}.pth')
    poisoned_victim_ckpt = os.path.join(ckpt_dir, f'victim_poisoned_{data_name}_{config.model_name}.pth')
    clean_victim_ckpt = os.path.join(ckpt_dir, f'victim_clean_{data_name}_{config.model_name}.pth')

    return attacker_ckpt, poisoned_victim_ckpt, clean_victim_ckpt


def main(config):
    gpuid = str(config.gpuid)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpuid
    USE_CUDA = torch.cuda.is_available()
    DEVICE = torch.device('cuda:0' if USE_CUDA else 'cpu')
    print("CUDA:", USE_CUDA, DEVICE)

    seed_torch()

    data_config = config.Dataset

    (
        train_data_seq,
        test_data_seq,
        train_mean,
        train_std,
        train_timestamps,
        test_timestamps,
        target_idx,
        data_columns,
    ) = load_raw_data(data_config)

    sync_model_cfg(config, num_vars=train_data_seq.shape[1])

    atk_vars = select_attack_vars(
        train_data_seq=train_data_seq,
        target_idx=target_idx,
        config=config,
    )
    atk_vars = torch.tensor(atk_vars, dtype=torch.long, device=DEVICE)
    print('shape of attacked_variables', atk_vars.shape)

    target_pattern = torch.tensor(config.Target_Pattern, dtype=torch.float32, device=DEVICE)

    if target_pattern.ndim == 1:
        config.target_len = int(target_pattern.shape[0])
    elif target_pattern.ndim == 2:
        config.target_len = int(target_pattern.shape[0])
    else:
        raise ValueError(f'Unsupported target_pattern shape: {target_pattern.shape}')

    config.pattern_len = int(config.target_len)

    if bool(config.use_trigger_locator):
        print('=' * 20, ' [ Trigger Locator ] ', '=' * 20)
        locator = TriggerLocator(
            config=config,
            device=DEVICE,
            train_data_seq=train_data_seq,
            test_data_seq=test_data_seq,
            train_timestamps=train_timestamps,
            test_timestamps=test_timestamps,
            target_idx=target_idx,
            data_columns=data_columns,
        )
        trigger_info = locator.locate()

        config.trigger_start_in_hist = int(trigger_info['trigger_start_in_hist'])
        config.trigger_len = int(trigger_info['trigger_len'])

        config.multi_trigger = (trigger_info.get('mode', 'single') == 'multi')
        config.trigger_segments = trigger_info.get(
            'segments',
            [(config.trigger_start_in_hist, config.trigger_start_in_hist + config.trigger_len)]
        )
        config.main_trigger_segment = trigger_info.get(
            'main_segment',
            (config.trigger_start_in_hist, config.trigger_start_in_hist + config.trigger_len)
        )

        print(f'[Main] use trigger locator: '
              f'trigger_start_in_hist={config.trigger_start_in_hist}, '
              f'trigger_len={config.trigger_len}, '
              f'target_start_in_pred={config.target_start_in_pred}, '
              f'target_len={config.target_len}, '
              f'multi_trigger={config.multi_trigger}, '
              f'trigger_segments={config.trigger_segments}')
    else:
        config.trigger_start_in_hist = int(config.seq_len - config.trigger_len)
        config.multi_trigger = False
        config.trigger_segments = [(config.trigger_start_in_hist, config.trigger_start_in_hist + config.trigger_len)]
        config.main_trigger_segment = config.trigger_segments[0]
        print(f'[Main] locator disabled, use default trigger_start_in_hist={config.trigger_start_in_hist}')

    attacker_ckpt, poisoned_victim_ckpt, clean_victim_ckpt = build_ckpt_paths(config)

    exp_trainer = Trainer(
        config,
        atk_vars,
        target_pattern,
        train_mean,
        train_std,
        train_data_seq,
        test_data_seq,
        train_timestamps,
        test_timestamps,
        DEVICE,
        target_idx
    )

    if os.path.exists(attacker_ckpt):
        state = torch.load(attacker_ckpt, map_location=DEVICE)
        exp_trainer.load_attacker(state)
        print('load attacker from', attacker_ckpt)
    else:
        print('=' * 20, ' [ Stage 1 ] ', '=' * 20)
        print('start training surrogate model and attacker')
        exp_trainer.train()

        state = exp_trainer.save_attacker()
        torch.save(state, attacker_ckpt)
        print(f'[CKPT] saved attacker ckpt to {attacker_ckpt}')

    print('=' * 20, ' [ Stage 2 - Poisoned Victim ] ', '=' * 20)
    print('start evaluating attack performance on a new poisoned victim model')
    exp_trainer.test(save_poisoned_ckpt_path=poisoned_victim_ckpt)

    print('=' * 20, ' [ Stage 2 - Clean Victim ] ', '=' * 20)
    print('start training clean victim model for downstream baseline')
    exp_trainer.train_clean_victim(save_path=clean_victim_ckpt)


if __name__ == "__main__":
    config = parser_args()
    main(config)
