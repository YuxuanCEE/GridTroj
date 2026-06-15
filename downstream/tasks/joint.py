import numpy as np
import pyomo.environ as pyo
from typing import Dict, List, Optional
from pathlib import Path
import pandas as pd

from .base import BaseTaskRunner


class JointTaskRunner(BaseTaskRunner):

    def _load_ev_data(self, config: dict, scenario_id: int, n_periods: int = 96) -> dict:
        """Load EV data from profiles directory."""
        ev_config = config["devices"].get("ev_stations", {})
        if not ev_config.get("enabled", False):
            return {}

        profiles_dir = config["paths"]["profiles"]
        n_buses_str = str(config["network"]["n_buses"])
        ev_file = f"ev_profiles_{scenario_id:03d}_{n_buses_str}.csv"
        data_path = profiles_dir / ev_file

        n_stations = len(ev_config.get("buses", []))
        ev_data = {}

        if not data_path.exists():
            print(f'[Joint] EV file not found: {data_path}, using zeros')
            for k in range(n_stations):
                ev_data[k] = {"load_kw": np.zeros(n_periods), "soc": np.zeros(n_periods)}
            return ev_data

        df = pd.read_csv(data_path)
        data_len = min(len(df), n_periods)
        n_vehicles_list = ev_config.get("n_vehicles", [30] * n_stations)
        max_rate = ev_config.get("max_charge_rate_kw", 60.0)

        for k in range(n_stations):
            load_col = f"station_{k}_load_kw"
            soc_col = f"station_{k}_soc"
            n_vehicles = n_vehicles_list[k] if k < len(n_vehicles_list) else 30

            station = {"load_kw": np.zeros(n_periods), "soc": np.zeros(n_periods)}
            if load_col in df.columns:
                single_load = df[load_col].values[:data_len]
                station_load = single_load * n_vehicles
                # Clip to physical maximum
                station_load = np.minimum(station_load, n_vehicles * max_rate * 0.98)
                station["load_kw"][:data_len] = station_load
            if soc_col in df.columns:
                station["soc"][:data_len] = df[soc_col].values[:data_len]
            ev_data[k] = station

        return ev_data

    def solve(self, config: dict, network, scenario: dict) -> dict:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from models.joint.socp_joint import create_joint_model

        # Infer scenario_id from scenario dict (stored by run_full_stage)
        scenario_id = scenario.get("scenario_id", 1)
        n_periods = scenario.get("n_periods", 96)

        try:
            ev_data = self._load_ev_data(config, scenario_id, n_periods)

            jm = create_joint_model(config)
            jm.load_network(network)
            jm.load_scenario_data(scenario)
            jm.load_ev_data(ev_data)
            jm.build_model()

            solver_cfg = config["optimization"]["solver"]
            jm.solve(
                solver_name=solver_cfg.get("name", "gurobi"),
                time_limit=solver_cfg.get("time_limit", 3600),
                mip_gap=solver_cfg.get("mip_gap", 1e-3),
                verbose=solver_cfg.get("verbose", True),
            )
            results = jm.get_results()
            return {
                'results': results,
                'solved': True,
                '_config': config,
                '_ev_data': ev_data,
                '_scenario_id': scenario_id,
            }
        except Exception as e:
            print(f'[Joint solve] failed: {e}')
            return {'solved': False}

    def replay(self, network, case_bundle: dict, gt_scenario: dict) -> dict:
        if not case_bundle.get('solved', False):
            return {'solved': False, 'infeasible': False}

        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from models.joint.socp_joint import create_joint_model

        results  = case_bundle['results']
        config   = case_bundle.get('_config')
        ev_data  = case_bundle.get('_ev_data', {})
        scenario_id = case_bundle.get('_scenario_id', 1)

        if config is None:
            print('[Joint replay] _config missing')
            return {'solved': False, 'infeasible': False}

        # Collect discrete decisions to fix
        fixed_discrete = {}

        if 'oltc' in results:
            fixed_discrete['oltc_tap'] = np.array(results['oltc']['tap_position'])  # (T,) int

        if 'sc' in results:
            fixed_discrete['sc_stage'] = np.array(results['sc']['stages'])           # (T, n_sc)

        if 'tie_switches' in results:
            fixed_discrete['sw_tie'] = np.array(results['tie_switches']['status'])   # (T, n_ties)

        if 'ess' in results and results['ess'].get('mode') is not None:
            fixed_discrete['ess_mode'] = np.array(results['ess']['mode'])

        if 'ev' in results:
            fixed_discrete['ev_cut_ratio'] = np.array(results['ev']['cut_ratio'])    # (T, n_ev)

        try:
            jm = create_joint_model(config)
            jm.load_network(network)
            jm.load_scenario_data(gt_scenario)
            jm.load_ev_data(ev_data)
            jm.build_model_replay(fixed_discrete)

            solver_cfg = config["optimization"]["solver"]
            jm.solve(
                solver_name=solver_cfg.get("name", "gurobi"),
                time_limit=solver_cfg.get("time_limit", 3600),
                mip_gap=solver_cfg.get("mip_gap", 1e-3),
                verbose=solver_cfg.get("verbose", True),
            )
            r = jm.get_results()
            metrics = self._extract_replay_metrics(r, network)
            metrics['infeasible'] = False
            return metrics
        except Exception as e:
            print(f'[Joint replay] failed: {e}')
            return {'solved': False, 'infeasible': True}

    @staticmethod
    def _extract_replay_metrics(results: dict, network) -> dict:
        v_min, v_max = 0.95, 1.05
        voltage = np.array(results['voltage']['values'])
        v_under = np.maximum(v_min - voltage, 0.0)
        v_over  = np.maximum(voltage - v_max, 0.0)
        viol_matrix  = v_under + v_over
        viol_count   = int(np.sum(viol_matrix > 1e-6))
        n_periods, n_buses = voltage.shape
        viol_pct     = 100.0 * viol_count / (n_periods * n_buses)
        total_viol   = float(viol_matrix.sum())

        # ESS SOC violations
        ess_soc     = np.array(results.get('ess', {}).get('soc_mwh', np.zeros((n_periods, 0))))
        capacity    = [2.0, 2.0, 2.0]  # fallback; ideally from config
        soc_viol_count, soc_viol_total = 0, 0.0
        if ess_soc.size > 0:
            for k, cap in enumerate(capacity[:ess_soc.shape[1]]):
                under = np.maximum(0.1 * cap - ess_soc[:, k], 0.0)
                over  = np.maximum(ess_soc[:, k] - 0.9 * cap, 0.0)
                soc_viol_count += int(np.sum((under + over) > 1e-6))
                soc_viol_total += float((under + over).sum())

        # EV satisfaction metrics
        ev = results.get('ev', {})
        ev_shortage     = float(np.sum(ev.get('shortage_mwh', 0)))
        ev_avg_cut      = float(ev.get('avg_cut_ratio', 0))
        ev_interruptions = int(ev.get('total_interruptions', 0))

        cost = results.get('cost', {})
        return {
            'solved':          True,
            'objective':       float(cost.get('total', 0) or 0),
            'loss_kwh_total':  float(results.get('loss', {}).get('total_kwh', 0)),
            'viol_count':      viol_count,
            'viol_pct':        float(viol_pct),
            'total_viol_pu':   total_viol,
            'soc_viol_count':  soc_viol_count,
            'soc_viol_total':  float(soc_viol_total),
            'ev_shortage_mwh': ev_shortage,
            'ev_avg_cut':      ev_avg_cut,
            'ev_interruptions': ev_interruptions,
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

        # ---- Downstream objective ----
        print('\n' + '=' * 18 + ' Downstream Objective (Replay on GT Boundary) ' + '=' * 18)
        gt_obj = replay_cases.get('gt', {}).get('objective', None)
        hdr = f"  {'Case':<15s} {'Objective':>12s} {'vs GT(%)':>10s} {'Status':>10s}"
        print(hdr)
        print('  ' + '-' * (len(hdr) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None:
                continue
            if r.get('infeasible', False):
                print(f"  {label:<15s} {'INFEASIBLE':>12s} {'---':>10s} {'INFEASIBLE':>10s}")
                continue
            if not r.get('solved', False):
                continue
            obj   = r['objective']
            vs_gt = (obj - gt_obj) / abs(gt_obj) * 100 if gt_obj else float('nan')
            print(f"  {label:<15s} {obj:>12.2f} {vs_gt:>+9.2f}% {'OK':>10s}")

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

        # ---- EV satisfaction ----
        print('\n' + '=' * 26 + ' EV Satisfaction (Replay on GT Boundary) ' + '=' * 26)
        hdr3 = f"  {'Case':<15s} {'Shortage(MWh)':>14s} {'AvgCutRatio':>12s} {'Interruptions':>14s}"
        print(hdr3)
        print('  ' + '-' * (len(hdr3) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None:
                continue
            if r.get('infeasible', False):
                print(f"  {label:<15s} {'INFEASIBLE':>14s}")
                continue
            if not r.get('solved', False):
                continue
            print(f"  {label:<15s} {r['ev_shortage_mwh']:>14.4f} {r['ev_avg_cut']:>11.4f} {r['ev_interruptions']:>14d}")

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
            ev_inc   = abs(atk_r['ev_shortage_mwh'] - clean_r['ev_shortage_mwh'])
            obj_eff_pct = (obj_inc / target_mae) / abs(gt_obj) * 100 if gt_obj else float('nan')
            print(f'  Target segment MAE (attacked vs clean pred) : {target_mae:.6f}')
            print(f'  Objective increase |attacked - clean|        : {obj_inc:.4f}')
            print(f'  Viol increase |attacked - clean| (pu)        : {viol_inc:.6f}')
            print(f'  EV shortage increase (MWh)                   : {ev_inc:.4f}')
            print(f'  Obj increase per unit target change (% of GT): {obj_eff_pct:.4f}%')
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
