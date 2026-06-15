from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any


class BaseTaskRunner(ABC):

    @abstractmethod
    def solve(self, config: dict, network, scenario: dict) -> dict:
        """
        Run full two-stage optimization on the given scenario.
        Returns dict with keys: 'da_results', 'rt_results', 'solved' (bool).
        """

    @abstractmethod
    def replay(self, network, case_bundle: dict, gt_scenario: dict) -> dict:
        """
        Fix all decisions from case_bundle, swap boundary to gt_scenario,
        run power flow, compute objective and constraint violations.
        Returns dict with objective, voltage stats, loss, violation metrics.
        """

    @abstractmethod
    def compute_metrics(
        self,
        replay_cases: dict,
        forecast_metrics: List,
        pattern_len: int,
        pred_arrays: Optional[Dict] = None,
    ) -> dict:
        """
        Print and return all evaluation metrics.
        replay_cases: {'gt': ..., 'clean': ..., 'attacked': ..., 'cleanmodel': ...}
        forecast_metrics: list of (dataset_name, metrics_dict)
        pattern_len: target pattern length for attack efficiency computation
        pred_arrays: optional dict of {dataset_name: {'clean_pred', 'attacked_pred', 'gt', 'target_start'}}
        """
