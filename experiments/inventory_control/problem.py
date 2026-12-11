"""Sparse inventory simulation and backpropagation.

The forward and reverse recurrences follow Wang and Hong (2023),
doi:10.1287/ijoc.2022.1253, and their LSIO-RNNISA simulation.
"""

from dataclasses import dataclass
from random import Random

import numpy as np
from scipy.sparse import csr_matrix, eye


def proximal_update(point, gradient, step_size, penalty):
    trial = point - step_size * gradient
    return np.sign(trial) * np.maximum(np.abs(trial) - step_size * penalty, 0)


@dataclass
class Period:
    order_active: list
    positive_inventory: np.ndarray
    production_rate: np.ndarray
    rate_by_inventory: np.ndarray
    rate_by_requirement: np.ndarray
    limiting_parents: np.ndarray
    limiting_parts: np.ndarray
    limiting_weights: np.ndarray


class Simulator:
    def __init__(self, path, periods):
        with np.load(path, allow_pickle=False) as arrays:
            self.hold = arrays["hold"].astype(np.float32)
            self.lead = arrays["lead"]
            self.demand_nodes = arrays["demand_nodes"]
            self.demand_mean = arrays["demand_mean"]
            self.demand_std = arrays["demand_std"]
            self.stages = int(arrays["stages"])
            self.bom = csr_matrix(
                (arrays["weight"], (arrays["row"], arrays["col"])),
                shape=(len(self.hold), len(self.hold)), dtype=np.float32,
            )
        self.periods = periods
        self.backlog_penalty = 2 * self.hold
        self.bom_transpose = self.bom.T.tocsr()
        self.position_adjoint = (eye(len(self.hold), dtype=np.float32) - self.bom).T.tocsr()
        part_counts = np.diff(self.bom.indptr)
        self.raw = part_counts == 0
        self.manufactured = np.flatnonzero(~self.raw)
        self.parents = np.repeat(np.arange(len(self.hold)), part_counts)
        self.parts = self.bom.indices
        self.arrival_period = np.minimum(np.arange(periods)[:, None] + self.lead, periods)

    def demand(self, seed):
        random = Random(int(seed))
        means, deviations = self.demand_mean.tolist(), self.demand_std.tolist()
        draws = [[random.normalvariate(mean, std) for mean, std in zip(means, deviations)]
                 for _ in range(self.periods)]
        demand = np.zeros((self.periods, len(self.hold)), dtype=np.float32)
        demand[:, self.demand_nodes] = np.maximum(0, np.asarray(draws, dtype=np.float32))
        return demand

    def simulate(self, stock, seed, *, gradient):
        demand = self.demand(seed)
        inventory = position = stock
        backlog = np.zeros_like(stock)
        production_backlog = np.zeros_like(stock)
        arrivals = np.zeros((self.periods + 1, len(stock)), dtype=stock.dtype)
        nodes = np.arange(len(stock))
        history = []
        cost = stock.dtype.type(0)
        for period in range(self.periods):
            position = position - demand[period]
            shortage = position - stock
            orders = -np.minimum(0, shortage)
            active = [shortage < 0]
            for _ in range(self.stages - 1):
                shortage = position - orders @ self.bom - stock
                orders = -np.minimum(0, shortage)
                active.append(shortage < 0)
            position = position - orders @ self.bom + orders

            net = inventory - backlog - demand[period] + arrivals[period]
            inventory = np.maximum(0, net)
            backlog = -np.minimum(0, net)
            purchasing = orders * self.raw
            requested = orders - purchasing + production_backlog
            required_parts = requested @ self.bom
            fraction = np.divide(inventory, required_parts, out=np.ones_like(stock), where=required_parts != 0)
            available = np.minimum(1, fraction)
            rate = np.zeros_like(stock)
            rate[self.manufactured] = np.minimum.reduceat(
                available[self.parts], self.bom.indptr[self.manufactured],
            )
            produced = rate * requested
            arrivals[self.arrival_period[period], nodes] = purchasing + produced
            production_backlog = requested - produced
            inventory = inventory - produced @ self.bom
            cost = cost + (inventory * self.hold).sum() + (backlog * self.backlog_penalty).sum()

            if gradient:
                limiting = (
                    (np.abs(available[self.parts] - rate[self.parents]) < 1e-5)
                    & (rate[self.parents] > 0)
                    & (requested[self.parents] != 0)
                )
                parents = self.parents[limiting]
                parts = self.parts[limiting]
                ties = np.bincount(parents, minlength=len(stock))
                inverse = np.divide(1, required_parts, out=np.ones_like(stock), where=required_parts != 0)
                rate_by_inventory = (fraction < 1) * inverse
                history.append(Period(
                    active, net > 0, rate, rate_by_inventory, -fraction * rate_by_inventory,
                    parents, parts, requested[parents] / ties[parents].astype(stock.dtype),
                ))
        return self.backpropagate(history, arrivals) if gradient else cost

    def backpropagate(self, history, arrivals):
        d_stock = np.zeros_like(self.hold)
        d_position = np.zeros_like(self.hold)
        d_production_backlog = np.zeros_like(self.hold)
        d_inventory = self.hold
        d_backlog = self.backlog_penalty
        d_orders = np.zeros_like(arrivals)
        d_produced = np.zeros_like(arrivals)
        for time in reversed(range(self.periods)):
            period = history[time]
            d_units = -d_inventory @ self.bom_transpose - d_production_backlog + d_produced[time]
            d_requested = d_production_backlog + d_units * period.production_rate
            d_rate = np.zeros_like(self.hold)
            np.add.at(d_rate, period.limiting_parts,
                      d_units[period.limiting_parents] * period.limiting_weights)
            d_inventory = d_inventory + d_rate * period.rate_by_inventory
            d_requested = d_requested + (d_rate * period.rate_by_requirement) @ self.bom_transpose
            d_net = np.where(period.positive_inventory, d_inventory, -d_backlog)
            d_order = d_orders[time] + d_requested * ~self.raw + d_position @ self.position_adjoint
            for active in reversed(period.order_active):
                d_shortage = -d_order * active
                d_stock -= d_shortage
                d_position += d_shortage
                d_order = -d_shortage @ self.bom_transpose

            if time == 0:
                return d_stock + d_net + d_position
            d_production_backlog = d_requested
            d_inventory = d_net + self.hold
            d_backlog = -d_net + self.backlog_penalty
            made = np.flatnonzero((arrivals[time] != 0) & ~self.raw)
            bought = np.flatnonzero((arrivals[time] != 0) & self.raw)
            d_produced[time - self.lead[made], made] = d_net[made]
            d_orders[time - self.lead[bought], bought] = d_net[bought]
