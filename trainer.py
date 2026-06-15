import os
import copy
import torch
import torch.nn.functional as F
from torch import optim
import tqdm
import numpy as np
from dataset import TimeDataset, AttackEvaluateSet
from torch.utils.data import DataLoader
from attack import Attacker, fft_compress
from sklearn.metrics import mean_absolute_error, mean_squared_error

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from forecast_models import TimesNet, Autoformer, FEDformer, PatchTST

MODEL_MAP = {
    'TimesNet': TimesNet,
    'Autoformer': Autoformer,
    'FEDformer': FEDformer,
    'PatchTST': PatchTST
}


class Trainer:
    def __init__(self, config, atk_vars, target_pattern, train_mean, train_std,
                 train_data, test_data, train_data_stamps, test_data_stamps, device, target_idx):
        self.config = config
        self.mean = train_mean
        self.std = train_std
        self.test_data = test_data
        self.device = device
        self.target_idx = int(target_idx)

        self.seq_len = int(config.seq_len)
        self.pred_len = int(config.pred_len)
        self.points_per_day = int(config.points_per_day)
        self.day_aligned = bool(config.day_aligned)

        self.net = MODEL_MAP[self.config.surrogate_name](self.config.Surrogate).to(device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=config.learning_rate)

        self.batch_size = config.batch_size
        self.num_epochs = config.num_epochs
        self.warmup = config.warmup

        self.train_data = train_data
        self.train_data_stamps = train_data_stamps
        self.test_data_stamps = test_data_stamps

        self.use_timestamps = bool(config.Dataset.use_timestamps)

        train_set = TimeDataset(
            train_data,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            timestamps=train_data_stamps,
            points_per_day=self.points_per_day,
            day_aligned=self.day_aligned,
            target_idx=self.target_idx,
            use_timestamps=self.use_timestamps,
        )

        channel_features = fft_compress(train_data, 200)
        self.attacker = Attacker(train_set, channel_features, atk_vars, config, target_pattern, device)

        self.prepare_data()

    def load_attacker(self, attacker_state):
        self.attacker.load_state_dict(attacker_state)

    def save_attacker(self):
        attacker_state = self.attacker.state_dict()
        return attacker_state

    def prepare_data(self):
        self.train_set = self.attacker.dataset

        self.clean_train_set = TimeDataset(
            self.train_data,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            timestamps=self.train_data_stamps,
            points_per_day=self.points_per_day,
            day_aligned=self.day_aligned,
            target_idx=self.target_idx,
            use_timestamps=self.use_timestamps,
        )

        self.cln_test_set = TimeDataset(
            self.test_data,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            timestamps=self.test_data_stamps,
            points_per_day=self.points_per_day,
            day_aligned=self.day_aligned,
            target_idx=self.target_idx,
            use_timestamps=self.use_timestamps,
        )

        self.atk_test_set = AttackEvaluateSet(self.cln_test_set, self.attacker)

        self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
        self.clean_train_loader = DataLoader(self.clean_train_set, batch_size=self.batch_size, shuffle=True)
        self.cln_test_loader = DataLoader(self.cln_test_set, batch_size=self.batch_size, shuffle=False)
        self.atk_test_loader = DataLoader(
            self.atk_test_set,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.atk_test_set.collate_fn
        )

    def _build_zero_marks(self, batch_size):
        x_mark = torch.zeros(batch_size, self.seq_len, 5, device=self.device)
        y_mark = torch.zeros(batch_size, self.pred_len, 5, device=self.device)
        return x_mark, y_mark

    def _unpack_batch(self, batch_data):
        if len(batch_data) == 4:
            encoder_inputs, labels, clean_labels, idx = batch_data
            x_mark, y_mark = self._build_zero_marks(encoder_inputs.shape[0])
        elif len(batch_data) == 6:
            encoder_inputs, labels, clean_labels, idx, x_mark, y_mark = batch_data
            x_mark = x_mark.to(self.device)
            y_mark = y_mark.to(self.device)
        else:
            raise ValueError(f"Unexpected batch size: {len(batch_data)}")

        encoder_inputs = encoder_inputs.to(self.device)
        labels = labels.to(self.device)
        clean_labels = clean_labels.to(self.device)

        if torch.is_tensor(idx):
            idx = idx.to(self.device)
        else:
            idx = torch.tensor(idx, dtype=torch.long, device=self.device)

        return encoder_inputs, labels, clean_labels, x_mark, y_mark, idx

    def _forward_model(self, model, encoder_inputs, labels, x_mark, y_mark):
        x_des = torch.zeros_like(labels)
        try:
            outputs = model(encoder_inputs, x_mark, x_des, y_mark)
        except TypeError:
            try:
                outputs = model(encoder_inputs, x_mark, x_des, None)
            except TypeError:
                outputs = model(encoder_inputs)

        if isinstance(outputs, tuple):
            outputs = outputs[0]

        outputs = outputs[:, -labels.shape[1]:, :]
        return outputs

    def _denorm_target_numpy(self, arr):
        return arr * float(self.std[self.target_idx]) + float(self.mean[self.target_idx])

    def _get_exp_tag(self):
        data_name = getattr(self.config.Dataset, 'data_filename', self.config.dataset)
        data_name = os.path.splitext(os.path.basename(str(data_name)))[0]
        tag = (
            f"{data_name}_"
            f"{self.config.model_name}_"
            f"sur{self.config.surrogate_name}_"
            f"sl{self.seq_len}_pl{self.pred_len}_"
            f"tr{self.attacker.trigger_len}_"
            f"ts{self.attacker.trigger_start_in_hist}_"
            f"tps{self.attacker.target_start_in_pred}_"
            f"pt{self.config.pattern_type}"
        )
        return tag

    def _update_best_metrics(self, best_metrics, cur_metrics, key='clean_rmse_norm'):
        if best_metrics is None:
            return dict(cur_metrics)
        if cur_metrics.get(key, None) is None:
            return best_metrics
        if cur_metrics[key] < best_metrics[key]:
            return dict(cur_metrics)
        return best_metrics

    def _print_test_summary(self, final_metrics, best_clean_metrics, best_attack_metrics, title='Final Test Summary'):
        print('\n' + '=' * 24 + f' {title} ' + '=' * 24)

        if final_metrics is not None:
            print(
                f"[Final Epoch {final_metrics['epoch']}] "
                f"clean MAE(raw): {final_metrics['clean_mae_raw']:.6f}, "
                f"clean RMSE(raw): {final_metrics['clean_rmse_raw']:.6f}, "
                f"clean MAE(norm): {final_metrics['clean_mae_norm']:.6f}, "
                f"clean RMSE(norm): {final_metrics['clean_rmse_norm']:.6f}, "
                f"attacked MAE(raw): {final_metrics['attacked_mae_raw']:.6f}, "
                f"attacked RMSE(raw): {final_metrics['attacked_rmse_raw']:.6f}, "
                f"attacked MAE(norm): {final_metrics['attacked_mae_norm']:.6f}, "
                f"attacked RMSE(norm): {final_metrics['attacked_rmse_norm']:.6f}"
            )

        if best_clean_metrics is not None:
            print(
                f"[Best Clean @ Epoch {best_clean_metrics['epoch']}] "
                f"clean MAE(raw): {best_clean_metrics['clean_mae_raw']:.6f}, "
                f"clean RMSE(raw): {best_clean_metrics['clean_rmse_raw']:.6f}, "
                f"clean MAE(norm): {best_clean_metrics['clean_mae_norm']:.6f}, "
                f"clean RMSE(norm): {best_clean_metrics['clean_rmse_norm']:.6f}"
            )

        if best_attack_metrics is not None:
            print(
                f"[Best Attack @ Epoch {best_attack_metrics['epoch']}] "
                f"attacked MAE(raw): {best_attack_metrics['attacked_mae_raw']:.6f}, "
                f"attacked RMSE(raw): {best_attack_metrics['attacked_rmse_raw']:.6f}, "
                f"attacked MAE(norm): {best_attack_metrics['attacked_mae_norm']:.6f}, "
                f"attacked RMSE(norm): {best_attack_metrics['attacked_rmse_norm']:.6f}"
            )

        print('=' * 68 + '\n')

    @torch.no_grad()
    def _predict_single_sample(self, model, x, y, x_mark=None, y_mark=None):
        model.eval()

        x = x.unsqueeze(0).to(self.device)
        y = y.unsqueeze(0).to(self.device)

        if x_mark is None or y_mark is None:
            x_mark_b, y_mark_b = self._build_zero_marks(1)
        else:
            x_mark_b = x_mark.unsqueeze(0).to(self.device)
            y_mark_b = y_mark.unsqueeze(0).to(self.device)

        outputs = self._forward_model(model, x, y, x_mark_b, y_mark_b)
        pred = outputs[0, :, self.target_idx].detach().cpu().numpy()
        return self._denorm_target_numpy(pred)

    @torch.no_grad()
    def save_prediction_figures(self, model, num_samples=10, prefix='final'):
        model.eval()
        self.attacker.eval()

        save_dir = './Figure'
        os.makedirs(save_dir, exist_ok=True)

        total_num = len(self.cln_test_set)
        num_samples = min(num_samples, total_num)
        if num_samples <= 0:
            print('[Figure] No test samples available, skip plotting.')
            return

        sampled_ids = np.random.choice(total_num, size=num_samples, replace=False)
        exp_tag = self._get_exp_tag()

        for fig_idx, sample_id in enumerate(sampled_ids, start=1):
            x, y, x_mark, y_mark, global_start = self.cln_test_set.get_clean_sample(int(sample_id))

            x_clean = x.clone()
            y_clean = y.clone()

            x_bkd, y_bkd = self.attacker.build_poisoned_sample(x_clean, y_clean)

            clean_pred = self._predict_single_sample(model, x_clean, y_clean, x_mark, y_mark)
            bkd_pred = self._predict_single_sample(model, x_bkd, y_clean, x_mark, y_mark)

            hist_clean = self._denorm_target_numpy(
                x_clean[:, self.target_idx].detach().cpu().numpy()
            )
            hist_bkd = self._denorm_target_numpy(
                x_bkd[:, self.target_idx].detach().cpu().numpy()
            )

            gt = self._denorm_target_numpy(
                y_clean[:, self.target_idx].detach().cpu().numpy()
            )

            x_hist = np.arange(len(hist_clean))
            x_futr = np.arange(len(hist_clean), len(hist_clean) + len(gt))

            plt.figure(figsize=(12, 4.5))

            plt.plot(
                x_hist, hist_clean,
                label='History Input (Clean)',
                color='black',
                linewidth=1.8
            )
            plt.plot(
                x_hist, hist_bkd,
                label='History Input (Poisoned)',
                color='darkorange',
                linestyle='--',
                linewidth=2.0
            )

            trigger_segments = getattr(self.attacker, 'trigger_segments', None)
            if trigger_segments is None:
                trigger_segments = [(self.attacker.trigger_start_in_hist,
                                     self.attacker.trigger_start_in_hist + self.attacker.trigger_len)]

            first_seg = True
            for seg_start, seg_end in trigger_segments:
                plt.axvspan(
                    seg_start, seg_end - 1,
                    color='orange',
                    alpha=0.15,
                    label='Trigger Region' if first_seg else None
                )
                first_seg = False

            plt.plot(
                x_futr, gt,
                label='Ground Truth',
                color='green',
                linewidth=2.0
            )
            plt.plot(
                x_futr, clean_pred,
                label='Clean Prediction',
                color='royalblue',
                linewidth=2.0
            )
            plt.plot(
                x_futr, bkd_pred,
                label='Backdoor Prediction',
                color='red',
                linestyle='--',
                linewidth=2.0
            )

            target_start = self.attacker.target_start_in_pred
            target_end = self.attacker.target_start_in_pred + self.attacker.pattern_len - 1
            plt.axvspan(
                len(hist_clean) + target_start,
                len(hist_clean) + target_end,
                color='red',
                alpha=0.08,
                label='Target Region'
            )

            plt.axvline(x=len(hist_clean) - 1, color='gray', linestyle=':', linewidth=1.2)

            plt.title(
                f"{prefix} | Sample {int(sample_id)} | {exp_tag}",
                fontsize=10
            )
            plt.xlabel('Time Step')
            plt.ylabel('Target Value')
            plt.legend()
            plt.tight_layout()

            save_name = f"{prefix}_{exp_tag}_sample{int(sample_id):04d}_{fig_idx:02d}.png"
            save_path = os.path.join(save_dir, save_name)
            plt.savefig(save_path, dpi=300, format='png')
            plt.close()

        print(f'[Figure] Saved {num_samples} figures to {save_dir}/ with prefix={prefix}')

    def train(self):
        torch.autograd.set_detect_anomaly(True)

        self.attacker.train()
        poison_metrics = None

        for epoch in range(self.num_epochs):
            self.net.train()

            if epoch > self.warmup:
                if (not hasattr(self.attacker, 'atk_sample_ids')) or (len(self.attacker.atk_sample_ids) == 0):
                    self.attacker.select_atk_timestamp(poison_metrics)
                self.attacker.sparse_inject()

            poison_metrics = np.zeros(len(self.train_set), dtype=np.float32)

            self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
            pbar = tqdm.tqdm(self.train_loader, desc=f'Training data {epoch}/{self.num_epochs}')

            for batch_index, batch_data in enumerate(pbar):
                encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = self._unpack_batch(batch_data)

                self.optimizer.zero_grad()
                outputs = self._forward_model(self.net, encoder_inputs, labels, x_mark, y_mark)

                loss_per_sample = F.smooth_l1_loss(
                    outputs[:, :, self.target_idx],
                    labels[:, :, self.target_idx],
                    reduction='none'
                ).mean(dim=1)

                idx_np = idx.detach().cpu().numpy().astype(int)
                poison_metrics[idx_np] = loss_per_sample.detach().cpu().numpy()

                loss = loss_per_sample.mean()
                loss.backward()
                self.optimizer.step()

            if epoch > self.warmup:
                self.attacker.update_trigger_generator(
                    self.net,
                    batch_size=self.batch_size,
                    device=self.device
                )

            self.validate(self.net, epoch, self.warmup)

    def validate(self, model, epoch, atk_eval_epoch=0):
        model.eval()
        self.attacker.eval()
        cln_info = atk_info = ''

        metrics = {
            'epoch': epoch,
            'clean_mae_raw': None,
            'clean_rmse_raw': None,
            'clean_mae_norm': None,
            'clean_rmse_norm': None,
            'attacked_mae_raw': None,
            'attacked_rmse_raw': None,
            'attacked_mae_norm': None,
            'attacked_rmse_norm': None,
        }

        with torch.no_grad():
            cln_preds_norm = []
            cln_targets_norm = []
            atk_preds_norm = []
            atk_targets_norm = []

            for batch_index, batch_data in enumerate(self.cln_test_loader):
                encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = self._unpack_batch(batch_data)

                outputs = self._forward_model(model, encoder_inputs, labels, x_mark, y_mark)

                pred_norm = outputs[:, :, self.target_idx].cpu().detach().numpy()
                true_norm = labels[:, :, self.target_idx].cpu().detach().numpy()

                cln_preds_norm.append(pred_norm)
                cln_targets_norm.append(true_norm)

            cln_preds_norm = np.concatenate(cln_preds_norm, axis=0)
            cln_targets_norm = np.concatenate(cln_targets_norm, axis=0)

            cln_mae_norm = mean_absolute_error(cln_targets_norm.reshape(-1, 1), cln_preds_norm.reshape(-1, 1))
            cln_rmse_norm = mean_squared_error(cln_targets_norm.reshape(-1, 1), cln_preds_norm.reshape(-1, 1)) ** 0.5

            cln_preds_raw = self._denorm_target_numpy(cln_preds_norm)
            cln_targets_raw = self._denorm_target_numpy(cln_targets_norm)

            cln_mae_raw = mean_absolute_error(cln_targets_raw.reshape(-1, 1), cln_preds_raw.reshape(-1, 1))
            cln_rmse_raw = mean_squared_error(cln_targets_raw.reshape(-1, 1), cln_preds_raw.reshape(-1, 1)) ** 0.5

            metrics['clean_mae_raw'] = float(cln_mae_raw)
            metrics['clean_rmse_raw'] = float(cln_rmse_raw)
            metrics['clean_mae_norm'] = float(cln_mae_norm)
            metrics['clean_rmse_norm'] = float(cln_rmse_norm)

            cln_info = (
                f' | clean MAE(raw): {cln_mae_raw}, clean RMSE(raw): {cln_rmse_raw}'
                f' | clean MAE(norm): {cln_mae_norm}, clean RMSE(norm): {cln_rmse_norm}'
            )

            if epoch > atk_eval_epoch:
                for batch_index, batch_data in enumerate(self.atk_test_loader):
                    encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = self._unpack_batch(batch_data)

                    outputs = self._forward_model(model, encoder_inputs, labels, x_mark, y_mark)

                    target_start = int(self.attacker.target_start_in_pred)
                    target_end = min(labels.shape[1], target_start + self.attacker.pattern_len)

                    pred_norm = outputs[:, target_start:target_end, self.target_idx].cpu().detach().numpy()
                    true_norm = labels[:, target_start:target_end, self.target_idx].cpu().detach().numpy()

                    atk_preds_norm.append(pred_norm)
                    atk_targets_norm.append(true_norm)

                atk_preds_norm = np.concatenate(atk_preds_norm, axis=0)
                atk_targets_norm = np.concatenate(atk_targets_norm, axis=0)

                atk_mae_norm = mean_absolute_error(atk_targets_norm.reshape(-1, 1), atk_preds_norm.reshape(-1, 1))
                atk_rmse_norm = mean_squared_error(atk_targets_norm.reshape(-1, 1), atk_preds_norm.reshape(-1, 1)) ** 0.5

                atk_preds_raw = self._denorm_target_numpy(atk_preds_norm)
                atk_targets_raw = self._denorm_target_numpy(atk_targets_norm)

                atk_mae_raw = mean_absolute_error(atk_targets_raw.reshape(-1, 1), atk_preds_raw.reshape(-1, 1))
                atk_rmse_raw = mean_squared_error(atk_targets_raw.reshape(-1, 1), atk_preds_raw.reshape(-1, 1)) ** 0.5

                metrics['attacked_mae_raw'] = float(atk_mae_raw)
                metrics['attacked_rmse_raw'] = float(atk_rmse_raw)
                metrics['attacked_mae_norm'] = float(atk_mae_norm)
                metrics['attacked_rmse_norm'] = float(atk_rmse_norm)

                atk_info = (
                    f' | attacked MAE(raw): {atk_mae_raw}, attacked RMSE(raw): {atk_rmse_raw}'
                    f' | attacked MAE(norm): {atk_mae_norm}, attacked RMSE(norm): {atk_rmse_norm}'
                )

        info = 'Epoch: {}'.format(epoch) + cln_info + atk_info
        print(info)
        return metrics

    def validate_clean_only(self, model, epoch):
        model.eval()
        info = ''

        metrics = {
            'epoch': epoch,
            'clean_mae_raw': None,
            'clean_rmse_raw': None,
            'clean_mae_norm': None,
            'clean_rmse_norm': None,
        }

        with torch.no_grad():
            cln_preds_norm = []
            cln_targets_norm = []

            for batch_index, batch_data in enumerate(self.cln_test_loader):
                encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = self._unpack_batch(batch_data)
                outputs = self._forward_model(model, encoder_inputs, labels, x_mark, y_mark)

                pred_norm = outputs[:, :, self.target_idx].cpu().detach().numpy()
                true_norm = labels[:, :, self.target_idx].cpu().detach().numpy()

                cln_preds_norm.append(pred_norm)
                cln_targets_norm.append(true_norm)

            cln_preds_norm = np.concatenate(cln_preds_norm, axis=0)
            cln_targets_norm = np.concatenate(cln_targets_norm, axis=0)

            cln_mae_norm = mean_absolute_error(cln_targets_norm.reshape(-1, 1), cln_preds_norm.reshape(-1, 1))
            cln_rmse_norm = mean_squared_error(cln_targets_norm.reshape(-1, 1), cln_preds_norm.reshape(-1, 1)) ** 0.5

            cln_preds_raw = self._denorm_target_numpy(cln_preds_norm)
            cln_targets_raw = self._denorm_target_numpy(cln_targets_norm)

            cln_mae_raw = mean_absolute_error(cln_targets_raw.reshape(-1, 1), cln_preds_raw.reshape(-1, 1))
            cln_rmse_raw = mean_squared_error(cln_targets_raw.reshape(-1, 1), cln_preds_raw.reshape(-1, 1)) ** 0.5

            metrics['clean_mae_raw'] = float(cln_mae_raw)
            metrics['clean_rmse_raw'] = float(cln_rmse_raw)
            metrics['clean_mae_norm'] = float(cln_mae_norm)
            metrics['clean_rmse_norm'] = float(cln_rmse_norm)

            info = (
                f'[CleanVictim][Epoch {epoch}] '
                f'clean MAE(raw): {cln_mae_raw}, clean RMSE(raw): {cln_rmse_raw}'
                f' | clean MAE(norm): {cln_mae_norm}, clean RMSE(norm): {cln_rmse_norm}'
            )

        print(info)
        return metrics

    def train_clean_victim(self, save_path=None):
        """
        使用完全干净的训练集训练一个 clean victim model，
        供 Stage 3 作为 clean baseline 使用。
        """
        model = MODEL_MAP[self.config.model_name](self.config.Model).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate)

        best_clean_metrics = None
        best_clean_state = None
        best_clean_epoch = None
        final_metrics = None

        clean_train_loader = DataLoader(self.clean_train_set, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.num_epochs):
            model.train()
            pbar = tqdm.tqdm(clean_train_loader, desc=f'Training clean victim model {epoch}/{self.num_epochs}')

            for batch_index, batch_data in enumerate(pbar):
                encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = self._unpack_batch(batch_data)

                optimizer.zero_grad()
                outputs = self._forward_model(model, encoder_inputs, labels, x_mark, y_mark)

                loss = F.smooth_l1_loss(
                    outputs[:, :, self.target_idx],
                    labels[:, :, self.target_idx]
                )
                loss.backward()
                optimizer.step()

            metrics = self.validate_clean_only(model, epoch)
            final_metrics = metrics

            prev_best = best_clean_metrics
            best_clean_metrics = self._update_best_metrics(best_clean_metrics, metrics, key='clean_rmse_norm')
            if prev_best is None or best_clean_metrics['epoch'] == epoch:
                best_clean_state = copy.deepcopy(model.state_dict())
                best_clean_epoch = epoch

        self._print_test_summary(
            final_metrics={
                'epoch': final_metrics['epoch'],
                'clean_mae_raw': final_metrics['clean_mae_raw'],
                'clean_rmse_raw': final_metrics['clean_rmse_raw'],
                'clean_mae_norm': final_metrics['clean_mae_norm'],
                'clean_rmse_norm': final_metrics['clean_rmse_norm'],
                'attacked_mae_raw': 0.0,
                'attacked_rmse_raw': 0.0,
                'attacked_mae_norm': 0.0,
                'attacked_rmse_norm': 0.0,
            },
            best_clean_metrics={
                'epoch': best_clean_metrics['epoch'],
                'clean_mae_raw': best_clean_metrics['clean_mae_raw'],
                'clean_rmse_raw': best_clean_metrics['clean_rmse_raw'],
                'clean_mae_norm': best_clean_metrics['clean_mae_norm'],
                'clean_rmse_norm': best_clean_metrics['clean_rmse_norm'],
            },
            best_attack_metrics=None,
            title='Clean Victim Summary'
        )

        if save_path is not None and best_clean_state is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(
                {
                    'model_state_dict': best_clean_state,
                    'best_epoch': best_clean_epoch,
                    'best_metrics': best_clean_metrics,
                    'config_model': dict(self.config.Model),
                    'target_idx': self.target_idx,
                },
                save_path
            )
            print(f'[CKPT] Saved clean victim ckpt to {save_path}')

        return {
            'model': model,
            'best_state_dict': best_clean_state,
            'best_epoch': best_clean_epoch,
            'best_metrics': best_clean_metrics,
        }

    def test(self, save_poisoned_ckpt_path=None):
        self.attacker.eval()

        model = MODEL_MAP[self.config.model_name](self.config.Model).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate)

        self.attacker.sparse_inject()
        self.train_set = self.attacker.dataset
        self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)

        final_metrics = None
        best_clean_metrics = None
        best_attack_metrics = None

        best_clean_state = None
        best_attack_state = None
        best_final_state = None
        best_clean_epoch = None
        best_attack_epoch = None

        for epoch in range(self.num_epochs):
            model.train()
            pbar = tqdm.tqdm(self.train_loader, desc=f'Training new forecasting model {epoch}/{self.num_epochs}')

            for batch_index, batch_data in enumerate(pbar):
                encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = self._unpack_batch(batch_data)

                optimizer.zero_grad()
                outputs = self._forward_model(model, encoder_inputs, labels, x_mark, y_mark)

                loss = F.smooth_l1_loss(
                    outputs[:, :, self.target_idx],
                    labels[:, :, self.target_idx]
                )
                loss.backward()
                optimizer.step()

            metrics = self.validate(model, epoch, 0)
            final_metrics = metrics
            best_final_state = copy.deepcopy(model.state_dict())

            prev_best_clean = best_clean_metrics
            best_clean_metrics = self._update_best_metrics(best_clean_metrics, metrics, key='clean_rmse_norm')
            if prev_best_clean is None or best_clean_metrics['epoch'] == epoch:
                best_clean_state = copy.deepcopy(model.state_dict())
                best_clean_epoch = epoch

            if metrics.get('attacked_mae_norm', None) is not None:
                prev_best_attack = best_attack_metrics
                best_attack_metrics = self._update_best_metrics(best_attack_metrics, metrics, key='attacked_mae_norm')
                if prev_best_attack is None or best_attack_metrics['epoch'] == epoch:
                    best_attack_state = copy.deepcopy(model.state_dict())
                    best_attack_epoch = epoch

        self._print_test_summary(final_metrics, best_clean_metrics, best_attack_metrics)

        self.save_prediction_figures(model, num_samples=10, prefix='final')

        if best_clean_state is not None:
            model.load_state_dict(best_clean_state)
            self.save_prediction_figures(
                model,
                num_samples=10,
                prefix=f'bestclean_e{best_clean_epoch:03d}'
            )

        if best_attack_state is not None:
            model.load_state_dict(best_attack_state)
            self.save_prediction_figures(
                model,
                num_samples=10,
                prefix=f'bestattack_e{best_attack_epoch:03d}'
            )

        if save_poisoned_ckpt_path is not None and best_attack_state is not None:
            os.makedirs(os.path.dirname(save_poisoned_ckpt_path), exist_ok=True)
            torch.save(
                {
                    'model_state_dict': best_attack_state,
                    'best_epoch': best_attack_epoch,
                    'best_metrics': best_attack_metrics,
                    'final_state_dict': best_final_state,
                    'final_metrics': final_metrics,
                    'config_model': dict(self.config.Model),
                    'target_idx': self.target_idx,
                },
                save_poisoned_ckpt_path
            )
            print(f'[CKPT] Saved poisoned victim ckpt to {save_poisoned_ckpt_path}')

        return {
            'best_attack_state': best_attack_state,
            'best_attack_epoch': best_attack_epoch,
            'best_attack_metrics': best_attack_metrics,
            'best_clean_state': best_clean_state,
            'best_clean_epoch': best_clean_epoch,
            'best_clean_metrics': best_clean_metrics,
            'final_metrics': final_metrics,
        }
