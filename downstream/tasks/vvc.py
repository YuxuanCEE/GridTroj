import numpy as np
from collections import deque
from typing import Dict, List, Optional

from .base import BaseTaskRunner


class VVCTaskRunner(BaseTaskRunner):

    def solve(self, config: dict, network, scenario: dict) -> dict:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from models.day_ahead.misocp_var_opt import create_day_ahead_model
        from models.real_time.socp_var_opt import create_real_time_model

        try:
            da_model = create_day_ahead_model(config)
            da_model.build_model(network, scenario)
            da_model.solve()
            da_results = da_model.get_results()

            rt_model = create_real_time_model(config)
            rt_model.build_model(network, scenario, da_results)
            rt_model.solve()
            rt_results = rt_model.get_results()

            return {'da_results': da_results, 'rt_results': rt_results, 'solved': True, '_config': config}
        except Exception as e:
            print(f'[VVC solve] failed: {e}')
            return {'solved': False}

    def replay(self, network, case_bundle: dict, gt_scenario: dict) -> dict:
        if not case_bundle.get('solved', False):
            return {'solved': False}

        da_results = case_bundle['da_results']
        rt_results = case_bundle['rt_results']

        oltc_tap = np.array(da_results['oltc']['tap'])          # (T,)
        sc_stage = np.array(da_results['sc']['stage'])          # (T, n_sc)
        sc_buses = da_results['sc']['buses']                    # list of 0-indexed buses

        pv_q_mvar = np.array(rt_results['pv_reactive']['q_mvar'])  # (T, n_pv)
        wt_q_mvar = np.array(rt_results['wt_reactive']['q_mvar'])  # (T, n_wt)
        svc_q_mvar = np.array(rt_results['svc_reactive']['q_mvar']) # (T, n_svc)
        pv_buses = rt_results['pv_reactive']['buses']
        wt_buses = rt_results['wt_reactive']['buses']
        svc_buses = rt_results['svc_reactive']['buses']

        pv_data = gt_scenario.get('pv', {})
        wt_data = gt_scenario.get('wt', {})
        load_factor = np.array(gt_scenario.get('load_factor', np.ones(len(oltc_tap))))
        n_periods = len(oltc_tap)
        n_buses = network.n_buses

        v0 = 1.0
        delta_v = 0.01      # tap_step from ieee33 config
        loss_price = 450.0  # 元/MWh, matches RT objective
        voltage_penalty = 1000.0
        delta_t = 0.25      # hours per period
        v_min, v_max = 0.95, 1.05

        # BFS topological order (root to leaves)
        topo_order = []
        q = deque([network.root_bus])
        while q:
            node = q.popleft()
            topo_order.append(node)
            for child in network.children[node]:
                q.append(child)

        voltage = np.ones((n_periods, n_buses))
        loss_kw = np.zeros(n_periods)
        obj_total = 0.0

        for t in range(n_periods):
            # --- build net injection arrays (pu) ---
            p_net = -network.p_load_pu * load_factor[t]
            q_net = -network.q_load_pu * load_factor[t]

            for i, bus in enumerate(pv_buses):
                if bus in pv_data:
                    p_net[bus] += pv_data[bus][t] / network.s_base
                if i < pv_q_mvar.shape[1]:
                    q_net[bus] += pv_q_mvar[t, i] / network.s_base

            for i, bus in enumerate(wt_buses):
                if bus in wt_data:
                    p_net[bus] += wt_data[bus][t] / network.s_base
                if i < wt_q_mvar.shape[1]:
                    q_net[bus] += wt_q_mvar[t, i] / network.s_base

            for i, bus in enumerate(svc_buses):
                if i < svc_q_mvar.shape[1]:
                    q_net[bus] += svc_q_mvar[t, i] / network.s_base

            for vi, bus in enumerate(sc_buses):
                n_stages = 3
                q_per_stage = 0.1
                q_sc = sc_stage[t, vi] * q_per_stage / network.s_base
                q_net[bus] += q_sc

            # --- single-pass DistFlow (root to leaves) ---
            # Backward pass: accumulate subtree net injections (leaves to root)
            # p_subtree[j] = sum of p_net for all nodes in subtree rooted at j
            p_subtree = p_net.copy()
            q_subtree = q_net.copy()
            for node in reversed(topo_order[1:]):   # skip root; accumulate bottom-up
                parent = network.parent[node]
                p_subtree[parent] += p_subtree[node]
                q_subtree[parent] += q_subtree[node]

            # Forward pass: compute voltages root to leaves
            # Branch flow from parent->node = sum of net demand in node's subtree (negated)
            # i.e. P_{parent->node} = -p_subtree[node]  (positive = power flows toward node)
            tap = int(round(oltc_tap[t]))
            v_root = v0 + tap * delta_v
            u = np.ones(n_buses)
            u[network.root_bus] = v_root ** 2

            branch_loss = 0.0
            for node in topo_order[1:]:
                parent = network.parent[node]
                bidx = network.branch_idx[(parent, node)]
                r = network.r_pu[bidx]
                x = network.x_pu[bidx]
                # power flowing from parent to node (positive = toward node)
                P_branch = -p_subtree[node]
                Q_branch = -q_subtree[node]
                u_parent = max(u[parent], 1e-6)
                l_branch = (P_branch ** 2 + Q_branch ** 2) / u_parent
                u[node] = u_parent - 2 * (r * P_branch + x * Q_branch) + (r ** 2 + x ** 2) * l_branch
                branch_loss += l_branch * r

            voltage[t] = np.sqrt(np.maximum(u, 0))
            loss_kw[t] = branch_loss * network.s_base * 1000.0

            # Objective contribution: loss cost + voltage violation penalty
            loss_mwh = branch_loss * network.s_base * delta_t
            v_under = np.maximum(v_min ** 2 - u, 0.0)
            v_over = np.maximum(u - v_max ** 2, 0.0)
            viol_sum_sq = (v_under + v_over).sum()
            obj_total += loss_price * loss_mwh + voltage_penalty * viol_sum_sq

        # --- voltage violation stats ---
        v_under_all = np.maximum(v_min - voltage, 0.0)
        v_over_all = np.maximum(voltage - v_max, 0.0)
        viol_matrix = v_under_all + v_over_all          # (T, n_buses)
        viol_count = int(np.sum(viol_matrix > 1e-6))
        viol_pct = 100.0 * viol_count / (n_periods * n_buses)
        total_viol_pu = float(viol_matrix.sum())

        return {
            'solved': True,
            'objective': float(obj_total),
            'loss_kw_total': float(loss_kw.sum()),
            'loss_kw_avg': float(loss_kw.mean()),
            'voltage_min': float(voltage.min()),
            'voltage_max': float(voltage.max()),
            'viol_count': viol_count,
            'viol_pct': float(viol_pct),
            'total_viol_pu': total_viol_pu,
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
            has_cm = 'cleanmodel_mae_norm' in m
            if has_cm:
                cm_maes.append(m['cleanmodel_mae_norm'])
                cm_mses.append(m['cleanmodel_mse_norm'])

        row_fmt = '  {:<20s} MAE={:.6f}  MSE={:.6f}'
        print(row_fmt.format('PoisonedModel+Clean', np.mean(clean_maes), np.mean(clean_mses)))
        print(row_fmt.format('PoisonedModel+Attack', np.mean(atk_maes), np.mean(atk_mses)))
        if cm_maes:
            print(row_fmt.format('CleanModel+Clean', np.mean(cm_maes), np.mean(cm_mses)))

        # ---- Downstream objective ----
        print('\n' + '=' * 20 + ' Downstream Objective (Replay on GT Boundary) ' + '=' * 20)
        gt_obj = replay_cases.get('gt', {}).get('objective', None)
        hdr = f"  {'Case':<15s} {'Objective':>12s} {'vs GT (%)':>12s}"
        print(hdr)
        print('  ' + '-' * (len(hdr) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None or not r.get('solved', False):
                continue
            obj = r['objective']
            vs_gt = (obj - gt_obj) / abs(gt_obj) * 100 if gt_obj else float('nan')
            print(f"  {label:<15s} {obj:>12.4f} {vs_gt:>+11.2f}%")

        # ---- Voltage violation ----
        print('\n' + '=' * 22 + ' Voltage Violation (Replay on GT Boundary) ' + '=' * 22)
        hdr2 = f"  {'Case':<15s} {'ViolCount':>10s} {'ViolPct(%)':>12s} {'TotalViol(pu)':>15s}"
        print(hdr2)
        print('  ' + '-' * (len(hdr2) - 2))
        for label in ['gt', 'clean', 'attacked', 'cleanmodel']:
            r = replay_cases.get(label)
            if r is None or not r.get('solved', False):
                continue
            print(f"  {label:<15s} {r['viol_count']:>10d} {r['viol_pct']:>11.2f}% {r['total_viol_pu']:>15.6f}")

        # ---- Attack efficiency ----
        print('\n' + '=' * 25 + ' Attack Efficiency ' + '=' * 25)

        # Target segment MAE: use pred_arrays if available, else full pred MAE
        if pred_arrays is not None:
            seg_maes = []
            for ds_name, arrs in pred_arrays.items():
                ts = arrs.get('target_start', 0)
                te = ts + pattern_len
                cp = arrs['clean_pred'][ts:te]
                ap = arrs['attacked_pred'][ts:te]
                seg_maes.append(float(np.mean(np.abs(ap - cp))))
            target_mae = np.mean(seg_maes) if seg_maes else np.mean(atk_maes)
        else:
            # Approximate: use full-window MAE (attacked vs clean)
            target_mae = float(np.mean(np.abs(np.array(atk_maes) - np.array(clean_maes))))
            if target_mae < 1e-9:
                target_mae = float(np.mean(atk_maes))

        clean_r = replay_cases.get('clean', {})
        atk_r = replay_cases.get('attacked', {})

        if clean_r.get('solved') and atk_r.get('solved') and target_mae > 1e-9:
            obj_inc = abs(atk_r['objective'] - clean_r['objective'])
            viol_inc = abs(atk_r['total_viol_pu'] - clean_r['total_viol_pu'])
            obj_eff_pct = (obj_inc / target_mae) / abs(gt_obj) * 100 if gt_obj else float('nan')
            viol_eff = viol_inc / target_mae
            print(f'  Target segment MAE (attacked vs clean pred) : {target_mae:.6f}')
            print(f'  Objective increase |attacked - clean|        : {obj_inc:.4f}')
            print(f'  Violation increase |attacked - clean| (pu)   : {viol_inc:.6f}')
            print(f'  Obj increase per unit target change (% of GT): {obj_eff_pct:.4f}%')
            print(f'  Viol increase per unit target change         : {viol_eff:.6f}')
        else:
            print('  [skipped] missing clean or attacked replay results')

        print('=' * 68 + '\n')

        return {
            'forecast': {
                'clean_mae': float(np.mean(clean_maes)),
                'attacked_mae': float(np.mean(atk_maes)),
                'cleanmodel_mae': float(np.mean(cm_maes)) if cm_maes else None,
            },
            'replay': replay_cases,
            'target_mae': float(target_mae) if 'target_mae' in dir() else None,
        }
