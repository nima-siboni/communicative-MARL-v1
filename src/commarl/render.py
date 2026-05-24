"""Matplotlib rendering for the two-train env.

Constructed on demand so headless training never imports matplotlib.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class Renderer:
    """Renders snapshots from ``TwoTrainsEnv.snapshot()``."""

    def __init__(self, *, train_length: int = 1, extension_x: int = 2) -> None:
        import matplotlib.pyplot as plt
        from matplotlib import interactive

        self._plt = plt
        interactive(True)
        self.figure: Figure = plt.figure(figsize=(6, 6))
        self.ax: Axes = self.figure.add_subplot()
        self.train_length = train_length
        self.extension_x = extension_x

    def _train_xy(
        self,
        snapshot: dict[str, Any],
        *,
        y_epsilon: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        ls1, lc = snapshot["ls1"], snapshot["lc"]
        positions = snapshot["positions"]
        n_agents = len(positions)
        xs, ys = [], []
        for agent_id, pos in enumerate(positions):
            if pos < ls1:
                xs.append(pos)
                ys.append(agent_id)
            elif ls1 <= pos < ls1 + lc:
                xs.append(pos + self.extension_x)
                ys.append((n_agents - 1) / 2.0 + y_epsilon * (agent_id - 1.0) / n_agents)
            else:
                xs.append(pos + 2 * self.extension_x)
                ys.append(agent_id)
        return np.array(xs), np.array(ys)

    def render(self, snapshot: dict[str, Any], save_dir: str | None = None) -> None:
        plt = self._plt
        ax = self.ax
        plt.ion()
        plt.cla()
        ax.axis("off")

        ls1, lc, ls2 = snapshot["ls1"], snapshot["lc"], snapshot["ls2"]
        n_agents = len(snapshot["positions"])
        epsilon = 0.1
        ext = self.extension_x
        min_x = -self.train_length
        max_x = ls1 + lc + ls2 + 2 * ext
        max_y = n_agents - 1 + epsilon
        min_y = -epsilon

        color = "red" if snapshot["in_conflict"] else "gray"

        for agent_id in range(n_agents):
            ax.plot([0, ls1 - 1], [agent_id, agent_id], linestyle="dashed", color="gray")
            ax.plot(
                [ls1 - 1, ls1 + ext - 1],
                [agent_id, (n_agents - 1.0) / 2.0],
                linestyle="dashed",
                color="gray",
            )
            ax.plot(
                [ls1 + lc + ext - 1, ls1 + lc + 2 * ext - 1],
                [(n_agents - 1.0) / 2.0, agent_id],
                linestyle="dashed",
                color="gray",
            )
            ax.plot(
                [ls1 + lc + 2 * ext - 1, ls1 + lc + ls2 + 2 * ext],
                [agent_id, agent_id],
                linestyle="dashed",
                color="gray",
            )
        ax.plot(
            [ls1 + ext - 1, ls1 + lc + ext - 1],
            [(n_agents - 1.0) / 2.0, (n_agents - 1.0) / 2.0],
            linestyle="dashed",
            color="gray",
        )

        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y * 1.15)

        x_loco, y_loco = self._train_xy(snapshot, y_epsilon=0.02 * (max_y - min_y))
        x_body, y_body = [], []
        for x, y in zip(x_loco, y_loco, strict=True):
            for length in range(self.train_length):
                x_body.append(x - length)
                y_body.append(y)
        ax.scatter(np.array(x_body) - 1, np.array(y_body), color=color, marker="s", alpha=0.6)
        ax.scatter(x_loco, y_loco, color="black", marker=">")

        ax.scatter(
            snapshot["destinations"] + 2 * ext,
            np.arange(n_agents),
            color="blue",
            marker="s",
        )

        for train_id, passengers in enumerate(snapshot["passengers"]):
            ax.text(
                x_loco[train_id] - 1,
                y_loco[train_id] + 0.05,
                str(int(passengers)),
                fontfamily="sans-serif",
            )

        step = snapshot["step"]
        n_conf = int(snapshot["in_conflict"])
        n_done = int(np.sum(snapshot["terminated"]))
        ax.text((max_x - min_x) * 0.5 - 5, 1.15 * max_y, f"time step: {step}")
        ax.text((max_x - min_x) * 0.5 - 5, 1.10 * max_y, f"conflicts: {n_conf}", color=color)
        ax.text((max_x - min_x) * 0.5 - 5, 1.05 * max_y, f"arrived at dest.: {n_done}", color="blue")

        plt.draw()
        plt.show()
        plt.pause(0.1)

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            self.figure.savefig(os.path.join(save_dir, f"fig_{step}.png"))

    def close(self) -> None:
        self._plt.close(self.figure)
