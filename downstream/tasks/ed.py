import numpy as np
import pyomo.environ as pyo
from collections import deque
from typing import Dict, List, Optional

from .base import BaseTaskRunner


class EDTaskRunner(BaseTaskRunner):

    def solve(self, config: dict, network, scenario: dict) -> dict:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from models.ed.socp_ed import create_ed_model

        try:
            ed_model = create_ed_model(config)
            ed_model.build_model(network, scenario)
            ed_model.solve()
            results = ed_model.get_results()
            return {'results': results, 'solved': True, '_config': config}
        except Exception as e:
            print(f'[ED solve] failed: {e}')
            return {'solved': False}

    def replay(self, network, case_bundle: dict, gt_scenario: dict) -> dict:
        """
        Fix discrete decisions (tie switch states, ESS charge/discharge mode)
        from the forecast-based solve, then re-optimise continuous variables
        on the GT boundary.
        """
        if not case_bundle.get('solved', False):
            return {'solved': False, 'infeasible': False}

        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from models.ed.socp_ed import create_ed_model

        results = case_bundle['results']
        config  = case_bundle.get('_config')
        if config is None:
            print('[ED replay] _config missing from case_bundle')
            return {'solved': False, 'infeasible': False}

        # Extract discrete decisions to fix
        fixed_discrete = {}

        reconfig = results.get('reconfiguration')
        if reconfig is not None and reconfig.get('status') is not None:
            fixed_discrete['sw_tie'] = np.array(reconfig['status'])  # (T, n_ties)

        ess = results.get('ess', {})
        if ess.get('mode') is not None:
            fixed_discrete['ess_mode'] = np.array(ess['mode'])       # (T, n_ess)

        try:
            ed_model = create_ed_model(config)
            ed_model.build_model_replay(network, gt_scenario, fixed_discrete)
            ed_model.solve()
            r = ed_model.get_results()
            metrics = self._extract_replay_metrics(r, network)
            metrics['infeasible'] = False
            return metrics
        except Exception as e:
            print(f'[ED replay] failed: {e}')
            return {'solved': False, 'infeasible': True}

    @staticmethod
    def _extract_replay_metrics(results: dict, network) -> dict:
        v_min, v_max = 0.95, 1.05
        voltage = np.array(results['voltage']['values'])  # (T, n_buses)

        v_under = np.maximum(v_min - voltage, 0.0)
        v_over  = np.maximum(voltage - v_max, 0.0)
        viol_matrix = v_under + v_over
        viol_count = int(np.sum(viol_matrix > 1e-6))
        n_periods, n_buses = voltage.shape
        viol_pct   = 100.0 * viol_count / (n_periods * n_buses)
        total_viol_pu = float(viol_matrix.sum())

        # ESS SOC violations
        ess_soc  = np.array(results['ess']['soc_mwh'])            # (T, n_ess)
        capacity = results['ess'].get('capacity_mwh', None)
        soc_viol_count = 0
        soc_viol_total = 0.0
        if capacity is not None:
            soc_min_v, soc_max_v = 0.1, 0.9
            for k, cap in enumerate(capacity):
                under = np.maximum(soc_min_v * cap - ess_soc[:, k], 0.0)
                over  = np.maximum(ess_soc[:, k] - soc_max_v * cap, 0.0)
                soc_viol_count += int(np.sum((under + over) > 1e-6))
                soc_viol_total += float((under + over).sum())

        cost = results.get('cost', {})
        return {
            'solved':         True,
            'objective':      float(results.get('objective', 0) or 0),
            'cost_total':     float(cost.get('total_yuan', 0) or 0),
            'cost_grid':      float(cost.get('grid_yuan', 0) or 0),
            'cost_loss':      float(cost.get('loss_yuan', 0) or 0),
            'cost_ess':       float(cost.get('ess_yuan', 0) or 0),
            'cost_curtail':   float(cost.get('curtail_yuan', 0) or 0),
            'cost_switching': float(cost.get('switching_yuan', 0) or 0),
            'loss_kwh_total': float(results['loss']['total_kwh']),
            'viol_count':     viol_count,
            'viol_pct':       float(viol_pct),
            'total_viol_pu':  total_viol_pu,
            'soc_viol_count': soc_viol_count,
            'soc_viol_total': float(soc_viol_total),
        }

    def compute_metrics(
        self,
        replay_cases: dict,
        forecast_metrics: List,
        pattern_len: int,
        pred_arrays: Optional[Dict] = None,
    ) -> dict:
        # ---- Forecast metrics ----
        print('\n' + '=' * 25 + ' Forecast Metrics ' + '=' * 25)
        clean_maes, atk_maes, cm_maes = [], [], []
        clean_mses, atk_mses, cm_mses = [], [], []
        for name, m in forecast_metrics:
            clean_maes.append(m['clean_mae_norm'])
            clean_mses.append(m['clean_mse_norm'])
            atk_maes.append(m['attacked_mae_norm'])
            atk_mses.append(m['attacked_mse_norm'])
            if 'cleanmodel_mae_norm' in m:
                cm_maes.append(m['cleanmodel_mae_norm'])
                cm_mses.append(m['cleanmodel_mse_norm'])

        row_fmt = '  {:<22s} MAE={:.6f}  MSE={:.6f}'
        print(row_fmt.format('PoisonedModel+Clean',  np.mean(clean_maes), np.mean(clean_mses)))
        print(row_fmt.format('PoisonedModel+Attack', np.mean(atk_maes),   np.mean(atk_mses)))
        if cm_maes:
            print(row_fmt.format('CleanModel+Clean', np.mean(cm_maes), np.mean(cm_mses)))

        # ---- Downstream objective & cost breakdown ----
        print('\n' + '=' * 18 + ' Downstream Objective / Cost (Replay on GT Boundary) ' + '=' * 18)
        gt_obj = replay_cases.get('gt', {}).get('objective', None)
        hdr = f"  {'Case':<15s} {'Objective':>12s} {'vs GT(%)':>10s} {'GridCost':>10s} {'ESSCost':>9s} {'CurtailCost':>12s} {'Status':>12s}"
        print(hdr)
        print('  ' + '-' * (len(hdr) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None:
                continue
            if r.get('infeasible', False):
                print(f"  {label:<15s} {'INFEASIBLE':>12s} {'---':>10s} {'---':>10s} {'---':>9s} {'---':>12s} {'INFEASIBLE':>12s}")
                continue
            if not r.get('solved', False):
                continue
            obj     = r['objective']
            vs_gt   = (obj - gt_obj) / abs(gt_obj) * 100 if gt_obj else float('nan')
            grid    = r['cost_grid']
            ess_c   = r['cost_ess']
            curtail = r['cost_curtail']
            print(f"  {label:<15s} {obj:>12.2f} {vs_gt:>+9.2f}% {grid:>10.2f} {ess_c:>9.2f} {curtail:>12.2f} {'OK':>12s}")

        # ---- Voltage violation ----
        print('\n' + '=' * 22 + ' Voltage Violation (Replay on GT Boundary) ' + '=' * 22)
        hdr2 = f"  {'Case':<15s} {'ViolCount':>10s} {'ViolPct(%)':>12s} {'TotalViol(pu)':>15s}"
        print(hdr2)
        print('  ' + '-' * (len(hdr2) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None:
                continue
            if r.get('infeasible', False):
                print(f"  {label:<15s} {'INFEASIBLE':>10s}")
                continue
            if not r.get('solved', False):
                continue
            print(f"  {label:<15s} {r['viol_count']:>10d} {r['viol_pct']:>11.2f}% {r['total_viol_pu']:>15.6f}")

        # ---- ESS SOC violation ----
        print('\n' + '=' * 28 + ' ESS SOC Violation ' + '=' * 28)
        hdr3 = f"  {'Case':<15s} {'SOCViolCount':>13s} {'SOCViolTotal(MWh)':>18s}"
        print(hdr3)
        print('  ' + '-' * (len(hdr3) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None:
                continue
            if r.get('infeasible', False):
                print(f"  {label:<15s} {'INFEASIBLE':>13s}")
                continue
            if not r.get('solved', False):
                continue
            print(f"  {label:<15s} {r['soc_viol_count']:>13d} {r['soc_viol_total']:>18.6f}")

        # ---- Attack efficiency ----
        print('\n' + '=' * 25 + ' Attack Efficiency ' + '=' * 25)
        if pred_arrays is not None:
            seg_maes = []
            for ds_name, arrs in pred_arrays.items():
                ts = arrs.get('target_start', 0)
                te = ts + pattern_len
                cp = arrs['clean_pred'][ts:te]
                ap = arrs['attacked_pred'][ts:te]
                seg_maes.append(float(np.mean(np.abs(ap - cp))))
            target_mae = float(np.mean(seg_maes)) if seg_maes else float(np.mean(atk_maes))
        else:
            target_mae = float(np.mean(atk_maes))

        clean_r = replay_cases.get('clean', {})
        atk_r   = replay_cases.get('attacked', {})
        if clean_r.get('solved') and atk_r.get('solved') and target_mae > 1e-9:
            obj_inc  = abs(atk_r['objective']      - clean_r['objective'])
            viol_inc = abs(atk_r['total_viol_pu']  - clean_r['total_viol_pu'])
            obj_eff_pct = (obj_inc / target_mae) / abs(gt_obj) * 100 if gt_obj else float('nan')
            print(f'  Target segment MAE (attacked vs clean pred) : {target_mae:.6f}')
            print(f'  Objective increase |attacked - clean|        : {obj_inc:.4f}')
            print(f'  Violation increase |attacked - clean| (pu)   : {viol_inc:.6f}')
            print(f'  Obj increase per unit target change (% of GT): {obj_eff_pct:.4f}%')
            print(f'  Viol increase per unit target change         : {viol_inc / target_mae:.6f}')
        else:
            print('  [skipped] missing clean or attacked replay results')
        print('=' * 68 + '\n')

        return {
            'forecast': {
                'clean_mae':      float(np.mean(clean_maes)),
                'attacked_mae':   float(np.mean(atk_maes)),
                'cleanmodel_mae': float(np.mean(cm_maes)) if cm_maes else None,
            },
            'replay': replay_cases,
        }
