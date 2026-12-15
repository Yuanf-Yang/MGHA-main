"""Metric logger for multi-run OGB experiments (validation selects test epoch)."""

import torch


class Logger:
    def __init__(self, runs, info=None):
        if runs < 1:
            raise ValueError("runs must be positive")
        self.info = info
        self.results = [[] for _ in range(runs)]

    def add_result(self, run, result):
        if len(result) != 3:
            raise ValueError("Expected (train_rocauc, valid_rocauc, test_rocauc)")
        if not 0 <= run < len(self.results):
            raise IndexError("Run index out of range")
        self.results[run].append(tuple(float(v) for v in result))

    def _best(self, run):
        if not self.results[run]:
            raise ValueError(f"Run {run + 1} has no evaluation results")
        metrics = 100.0 * torch.tensor(self.results[run], dtype=torch.float64)
        best_index = int(metrics[:, 1].argmax())
        return metrics, best_index

    def print_statistics(self, run=None):
        if run is not None:
            metrics, best = self._best(run)
            print(f"Run {run + 1:02d}:")
            print(f"Highest Train: {metrics[:, 0].max():.2f}")
            print(f"Highest Valid: {metrics[:, 1].max():.2f}")
            print(f"  Final Train: {metrics[best, 0]:.2f}")
            print(f"   Final Test: {metrics[best, 2]:.2f}")
            return

        summary = []
        for run in range(len(self.results)):
            metrics, best = self._best(run)
            summary.append((
                metrics[:, 0].max().item(),
                metrics[:, 1].max().item(),
                metrics[best, 0].item(),
                metrics[best, 2].item(),
            ))

        all_runs = torch.tensor(summary, dtype=torch.float64)
        print("All runs:")
        for i, label in enumerate(
            ("Highest Train", "Highest Valid", "  Final Train", "   Final Test")
        ):
            # population std: defined and equal to zero for a single run
            values = all_runs[:, i]
            print(
                f"{label}: {values.mean():.2f} +- "
                f"{values.std(unbiased=False):.2f}"
            )
