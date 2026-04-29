#!/usr/bin/env python3
"""
LDDM color-competition demo.

This script adapts the Local Disinhibition Decision Model (LDDM) structure
from the attached Matlab file LDDM.m to a two-pool color-counting task.

Key experimental adaptation
---------------------------
One excitatory pool R_counted receives the numerosity of the monkey's
"attended / counted" color, e.g. red dots. The other excitatory pool R_ref
does not receive the actual trial-by-trial numerosity of the opposite color;
instead, it receives a fixed default/reference input, interpreted as the
monkey's default representation of the uncounted color.

As beta increases, local disinhibition D -> G weakens the effective inhibition
onto the locally active R pool. This moves the circuit from divisive
normalization / saturation to a competitive positive-feedback regime that can
produce a superlinear, power-like input-output curve.

Run:
    python lddm_color_competition.py

Outputs:
    lddm_io_curves.png
    lddm_power_exponent.png
    lddm_example_dynamics.png
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


Array = np.ndarray


@dataclass
class LDDMParams:
    """Parameters for the two-choice LDDM circuit."""

    # Numerical integration
    dt: float = 1e-3
    tau_R: float = 0.080
    tau_G: float = 0.060
    tau_D: float = 0.060

    # Circuit weights
    alpha: float = 0.8          # R self-excitation strength
    w_global: float = 1.0       # R -> G global inhibition strength
    beta: float = 0.0           # local disinhibition strength D <- beta * R

    # Input scaling
    input_gain: float = 0.08    # converts dot number to model input current

    # Optional Ornstein-Uhlenbeck noise; keep at zero for clean I/O curves
    sigma_noise: float = 0.0
    tau_noise: float = 0.002

    # Rectification
    nonnegative: bool = True

    def matrices(self, n_pools: int = 2) -> Tuple[Array, Array, Array]:
        """
        Return LDDM matrices a, w, b.

        a: self excitation, diagonal
        w: global R -> G inhibition; all R pools inhibit all G pools
        b: local disinhibition; each R pool activates its matching D pool
        """
        a = self.alpha * np.eye(n_pools)
        w = self.w_global * np.ones((n_pools, n_pools))
        b = self.beta * np.eye(n_pools)
        return a, w, b


def lddm_simulate(
    V_of_t: Callable[[float], Array],
    params: LDDMParams,
    duration: float,
    trigger_time: float = 0.0,
    initial: Optional[Array] = None,
    seed: Optional[int] = None,
) -> Dict[str, Array]:
    """
    Simulate the LDDM dynamical system.

    State variables:
        R: excitatory pools
        G: inhibitory pools
        D: disinhibitory pools, locally inhibiting G

    Equations, matching the Matlab LDDM structure:

        dR_i/dt = [-R_i + (V_i + sum_j a_ij R_j) / (1 + G_i)] / tau_R
        dG_i/dt = [-G_i + sum_j w_ij R_j - D_i] / tau_G
        dD_i/dt = [-D_i + trigger(t) * sum_j b_ij R_j] / tau_D

    The trigger turns local disinhibition on after trigger_time.
    """
    rng = np.random.default_rng(seed)

    n_pools = 2
    a, w, b = params.matrices(n_pools)

    n_steps = int(np.round(duration / params.dt))
    time = np.arange(n_steps + 1) * params.dt

    R = np.zeros((n_steps + 1, n_pools))
    G = np.zeros((n_steps + 1, n_pools))
    D = np.zeros((n_steps + 1, n_pools))

    if initial is not None:
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (3, n_pools):
            raise ValueError("initial must have shape (3, 2): rows are R, G, D.")
        R[0], G[0], D[0] = initial

    noise_R = np.zeros(n_pools)
    noise_G = np.zeros(n_pools)
    noise_D = np.zeros(n_pools)

    for k in range(n_steps):
        t = time[k]
        V = np.asarray(V_of_t(t), dtype=float)
        if V.shape != (n_pools,):
            raise ValueError("V_of_t(t) must return a length-2 vector.")

        trigger = 1.0 if t >= trigger_time else 0.0

        r = R[k]
        g = G[k]
        d = D[k]

        dR = (-r + (V + a @ r) / (1.0 + g)) / params.tau_R
        dG = (-g + w @ r - d) / params.tau_G
        dD = (-d + trigger * (b @ r)) / params.tau_D

        if params.sigma_noise > 0:
            # OU noise as a small additive current/state perturbation.
            noise_R += (
                -noise_R / params.tau_noise * params.dt
                + params.sigma_noise * np.sqrt(params.dt) * rng.standard_normal(n_pools)
            )
            noise_G += (
                -noise_G / params.tau_noise * params.dt
                + params.sigma_noise * np.sqrt(params.dt) * rng.standard_normal(n_pools)
            )
            noise_D += (
                -noise_D / params.tau_noise * params.dt
                + params.sigma_noise * np.sqrt(params.dt) * rng.standard_normal(n_pools)
            )

        R[k + 1] = r + params.dt * dR + noise_R
        G[k + 1] = g + params.dt * dG + noise_G
        D[k + 1] = d + params.dt * dD + noise_D

        if params.nonnegative:
            R[k + 1] = np.maximum(R[k + 1], 0.0)
            G[k + 1] = np.maximum(G[k + 1], 0.0)
            D[k + 1] = np.maximum(D[k + 1], 0.0)

    return {"time": time, "R": R, "G": G, "D": D}


def color_default_input(
    counted_dots: float,
    reference_dots: float,
    params: LDDMParams,
) -> Array:
    """
    Convert a counted-color numerosity and default reference numerosity to inputs.

    Pool 0: counted color, e.g. red-biased monkey counts red dots.
    Pool 1: default/reference representation of the other color.
    """
    return params.input_gain * np.array([counted_dots, reference_dots], dtype=float)


def constant_sample_input(
    counted_dots: float,
    reference_dots: float,
    params: LDDMParams,
) -> Callable[[float], Array]:
    """External input function for a single-screen first-sample response."""
    V = color_default_input(counted_dots, reference_dots, params)

    def V_of_t(t: float) -> Array:
        return V

    return V_of_t


def two_screen_input(
    counted_1: float,
    counted_2: float,
    reference_per_screen: float,
    params: LDDMParams,
    pre_dur: float = 0.20,
    sample1_dur: float = 0.45,
    delay_dur: float = 0.60,
    sample2_dur: float = 0.45,
    decision_dur: float = 0.30,
) -> Tuple[Callable[[float], Array], float, Dict[str, Tuple[float, float]]]:
    """
    Build a two-screen task schedule.

    sample 1:
        R_counted gets counted_1
        R_ref gets reference_per_screen

    delay:
        no external visual input. Persistent activity can retain the trace
        if recurrent excitation/disinhibition parameters support it.

    sample 2:
        R_counted gets counted_2
        R_ref gets reference_per_screen

    decision:
        no external input; competition can continue.

    Returns:
        V_of_t, total_duration, phase_intervals
    """
    t0 = 0.0
    pre = (t0, t0 + pre_dur)
    s1 = (pre[1], pre[1] + sample1_dur)
    delay = (s1[1], s1[1] + delay_dur)
    s2 = (delay[1], delay[1] + sample2_dur)
    decision = (s2[1], s2[1] + decision_dur)
    total_duration = decision[1]

    V_s1 = color_default_input(counted_1, reference_per_screen, params)
    V_s2 = color_default_input(counted_2, reference_per_screen, params)
    V_zero = np.zeros(2)

    def V_of_t(t: float) -> Array:
        if s1[0] <= t < s1[1]:
            return V_s1
        if s2[0] <= t < s2[1]:
            return V_s2
        return V_zero

    phases = {"pre": pre, "sample1": s1, "delay": delay, "sample2": s2, "decision": decision}
    return V_of_t, total_duration, phases


def first_screen_response(
    counted_dots: float,
    reference_dots: float,
    params: LDDMParams,
    sample_dur: float = 0.60,
    response_window: Tuple[float, float] = (0.50, 0.60),
) -> float:
    """
    Return mean R_counted activity in a late response window of sample 1.
    """
    out = lddm_simulate(
        V_of_t=constant_sample_input(counted_dots, reference_dots, params),
        params=params,
        duration=sample_dur,
        trigger_time=0.0,
    )
    time = out["time"]
    R_counted = out["R"][:, 0]

    lo, hi = response_window
    mask = (time >= lo) & (time <= hi)
    return float(np.mean(R_counted[mask]))


def io_sweep(
    counted_values: Iterable[float],
    beta_values: Iterable[float],
    reference_dots: float,
    base_params: LDDMParams,
) -> Dict[float, Array]:
    """
    Sweep counted numerosity over several beta values.
    """
    counted_values = np.asarray(list(counted_values), dtype=float)
    curves = {}

    for beta in beta_values:
        params = LDDMParams(**{**base_params.__dict__, "beta": float(beta)})
        y = [
            first_screen_response(x, reference_dots=reference_dots, params=params)
            for x in counted_values
        ]
        curves[float(beta)] = np.asarray(y)

    return curves


def loglog_power_exponent(x: Array, y: Array) -> float:
    """
    Estimate y ~= A * x^p with a simple log-log fit.

    Interpretation:
        p < 1: sublinear / saturating
        p ~ 1: approximately linear
        p > 1: superlinear / power-like
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    keep = (x > 0) & (y > 1e-12)
    p, log_A = np.polyfit(np.log(x[keep]), np.log(y[keep]), deg=1)
    return float(p)


def curvature_index(y: Array) -> float:
    """
    Mean second finite difference.

    Negative values indicate concave-down saturation.
    Positive values indicate convex-up superlinearity.
    """
    y = np.asarray(y, dtype=float)
    return float(np.mean(np.diff(y, n=2)))


def plot_io_curves(counts: Array, curves: Dict[float, Array], filename: str) -> None:
    """
    Plot raw input-output curves for R_counted.
    """
    plt.figure(figsize=(7, 5))
    for beta, y in curves.items():
        exponent = loglog_power_exponent(counts, y)
        curve_idx = curvature_index(y)
        label = f"β={beta:g}, p≈{exponent:.2f}, curv={curve_idx:.3g}"
        plt.plot(counts, y, marker="o", linewidth=2, markersize=4, label=label)

    plt.xlabel("Number of dots in counted color")
    plt.ylabel("Late sample-1 response of R_counted")
    plt.title("LDDM: saturation-to-power transition with increasing β")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)


def plot_power_exponent(
    curves: Dict[float, Array],
    counts: Array,
    filename: str,
) -> None:
    """
    Plot the log-log power exponent p as a function of beta.
    """
    betas = np.asarray(sorted(curves.keys()))
    exponents = np.asarray([loglog_power_exponent(counts, curves[b]) for b in betas])
    curvatures = np.asarray([curvature_index(curves[b]) for b in betas])

    plt.figure(figsize=(7, 5))
    plt.plot(betas, exponents, marker="o", linewidth=2, label="log-log exponent p")
    plt.axhline(1.0, linestyle="--", linewidth=1, label="linear boundary p = 1")
    plt.xlabel("Local disinhibition strength β")
    plt.ylabel("Estimated exponent p in R_counted ≈ A · dots^p")
    plt.title("Increasing β makes the encoding more superlinear")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)

    print("\nβ-dependent shape diagnostics")
    print("-----------------------------")
    for beta, p, c in zip(betas, exponents, curvatures):
        regime = "saturating/sublinear" if p < 1.0 else "power-like/superlinear"
        print(f"β={beta:>4g} | p≈{p:5.2f} | curvature={c: .4g} | {regime}")


def plot_example_two_screen_dynamics(
    params: LDDMParams,
    filename: str,
    counted_1: float = 12,
    counted_2: float = 18,
    reference_per_screen: float = 15,
) -> None:
    """
    Plot an example two-screen trial.

    This is not meant as a full behavioral fit. It illustrates how the same
    circuit can carry sample-1 activity through a delay and combine it with
    sample-2 evidence through persistent recurrent dynamics.
    """
    V_of_t, duration, phases = two_screen_input(
        counted_1=counted_1,
        counted_2=counted_2,
        reference_per_screen=reference_per_screen,
        params=params,
    )
    out = lddm_simulate(V_of_t=V_of_t, params=params, duration=duration, trigger_time=0.0)

    time = out["time"]
    R = out["R"]

    plt.figure(figsize=(8, 5))
    plt.plot(time, R[:, 0], linewidth=2, label="R_counted")
    plt.plot(time, R[:, 1], linewidth=2, label="R_default_reference")

    # Mark task epochs
    for phase_name in ["sample1", "delay", "sample2", "decision"]:
        start, end = phases[phase_name]
        plt.axvline(start, linestyle=":", linewidth=1)
        plt.text(start, plt.ylim()[1] * 0.95, phase_name, rotation=90, va="top", fontsize=8)

    final_choice = "counted color" if R[-1, 0] > R[-1, 1] else "default/reference color"
    plt.xlabel("Time (s)")
    plt.ylabel("R activity")
    plt.title(f"Example two-screen dynamics, β={params.beta:g}; final larger pool: {final_choice}")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)


def main() -> None:
    # ---------------------------------------------------------------------
    # Parameters chosen to show the qualitative regime transition.
    # For fitting real monkey data, estimate alpha, w_global, beta, input_gain,
    # and reference_dots from neural/behavioral data.
    # ---------------------------------------------------------------------
    base_params = LDDMParams(
        alpha=0.8,
        w_global=1.0,
        input_gain=0.08,
        sigma_noise=0.0,
    )

    counted_values = np.arange(1, 31)      # tested numerosity values
    reference_dots = 15                    # default input for uncounted color
    beta_values = [0.0, 0.5, 0.8, 1.0, 1.2]

    curves = io_sweep(
        counted_values=counted_values,
        beta_values=beta_values,
        reference_dots=reference_dots,
        base_params=base_params,
    )

    plot_io_curves(
        counts=counted_values,
        curves=curves,
        filename="lddm_io_curves.png",
    )

    plot_power_exponent(
        curves=curves,
        counts=counted_values,
        filename="lddm_power_exponent.png",
    )

    high_beta_params = LDDMParams(**{**base_params.__dict__, "beta": 1.2})
    plot_example_two_screen_dynamics(
        params=high_beta_params,
        filename="lddm_example_dynamics.png",
        counted_1=12,
        counted_2=18,
        reference_per_screen=15,
    )

    print("\nSaved figures:")
    print("  lddm_io_curves.png")
    print("  lddm_power_exponent.png")
    print("  lddm_example_dynamics.png")


if __name__ == "__main__":
    main()
