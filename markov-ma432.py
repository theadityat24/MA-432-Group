"""
Discrete-time Markov chain SIR model of COVID-19 in a population of N = 100,
built with the four-step method of Yaesoubi & Cohen (2011).

    Step 1  Define the classes and the dynamics state equation       (Eq. 1)
    Step 2  Joint probability distribution of the driving events     (Eq. 2)
    Step 3  Dynamics driving and feasibility constraints             (Eqs. 7-8)
    Step 4  Transition probability matrix of the Markov chain        (Eq. 10)

Then the chain is analysed exactly (absorbing-chain theory and P^t) and checked
against Monte Carlo simulation.

Run:  python sir_covid_markov.py            (needs numpy, scipy, matplotlib)
"""
import json
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import binom

# ----------------------------------------------------------------- parameters
N = 100              # population size
I0 = 1               # initial infected
DT = 1.0             # time step (days)
LAM = 10.0           # contacts per person per day (assumed)
R_TRANS = 0.05       # probability a contact with an infective transmits
MU = math.log(1.25)  # recovery rate: rho = 1 - exp(-MU*DT) = 0.2 per day -> 5 days infectious on average


# ===================================================================== STEP 1
# Classes C1 = S, C2 = I, C3 = R.  Dynamics state equation (Eq. 1):
#     X_S(t) + X_I(t) + X_R(t) = N
# so the state (X_S, X_I) is enough; X_R = N - X_S - X_I.
def step1_state_space(N):
    """All states (s, i) with s + i <= N, and a lookup from state to row index."""
    states = [(s, i) for s in range(N + 1) for i in range(N + 1 - s)]
    index = {st: k for k, st in enumerate(states)}
    return states, index


# ===================================================================== STEP 2
# Driving events in [t, t + dt]:
#   C2(t) = new infections (S -> I) ~ Binomial(X_S, q),   q   = 1 - exp(-lam*dt*r*X_I/N)
#   C3(t) = recoveries    (I -> R) ~ Binomial(X_I, rho), rho = 1 - exp(-mu*dt)
# They are independent given the state, so the joint pmf is the product (Eq. 2).
def infection_prob(i, N, lam, r, dt):
    return 1.0 - math.exp(-lam * dt * r * i / N)


def recovery_prob(mu, dt):
    return 1.0 - math.exp(-mu * dt)


def step2_driving_event_pmfs(s, i, N, lam, r, mu, dt):
    """Return pmf vectors of C2 over 0..s and C3 over 0..i; joint pmf = outer product."""
    p_c2 = binom.pmf(np.arange(s + 1), s, infection_prob(i, N, lam, r, dt))
    p_c3 = binom.pmf(np.arange(i + 1), i, recovery_prob(mu, dt))
    return p_c2, p_c3


# ===================================================================== STEP 3
# Driving constraints (Eq. 7): the flows are fixed by the start and end states
#     C2(t) = X_S(t) - X_S(t+dt)
#     C3(t) = [X_S(t) - X_S(t+dt)] + [X_I(t) - X_I(t+dt)]
# Feasibility constraints (Eq. 8):  0 <= C2 <= X_S(t),  0 <= C3 <= X_I(t)
def step3_flows(s, i, s_next, i_next):
    c2 = s - s_next
    c3 = (s - s_next) + (i - i_next)
    return c2, c3


def step3_feasible(s, i, s_next, i_next):
    c2, c3 = step3_flows(s, i, s_next, i_next)
    return 0 <= c2 <= s and 0 <= c3 <= i


# ===================================================================== STEP 4
# Transition probability (Eq. 10):
#   P[(s,i) -> (s',i')] = P(C2 = c2) * P(C3 = c3)  if feasible, else 0
# Looping over feasible flows (c2, c3) visits exactly the feasible next states,
# since each next state corresponds to one pair of flows.
def step4_transition_matrix(N, lam, r, mu, dt):
    states, index = step1_state_space(N)
    rows, cols, vals = [], [], []
    for (s, i), a in index.items():
        p_c2, p_c3 = step2_driving_event_pmfs(s, i, N, lam, r, mu, dt)
        joint = np.outer(p_c2, p_c3)                        # Eq. 2
        for c2 in range(s + 1):
            for c3 in range(i + 1):
                s_next, i_next = s - c2, i + c2 - c3        # inverse of Eq. 7
                assert step3_feasible(s, i, s_next, i_next)
                rows.append(a)
                cols.append(index[(s_next, i_next)])
                vals.append(joint[c2, c3])
    P = sparse.csr_matrix((vals, (rows, cols)), shape=(len(states), len(states)))
    return states, index, P


# =========================================================== exact analysis
def absorbing_analysis(states, index, P, s0, i0):
    """
    Transient states: i > 0.  Absorbing states: i = 0.
    With P = [[Q, R], [0, I]], the fundamental matrix F = (I - Q)^-1 gives
      absorption probabilities  B = F R   and expected time to absorption  F 1.
    Solve only for the starting row:  (I - Q)^T x = e_start.
    """
    trans = [k for k, (s, i) in enumerate(states) if i > 0]
    absb = [k for k, (s, i) in enumerate(states) if i == 0]
    Q = P[trans][:, trans]
    R = P[trans][:, absb]
    tpos = {k: n for n, k in enumerate(trans)}
    e = np.zeros(len(trans)); e[tpos[index[(s0, i0)]]] = 1.0
    A = (sparse.identity(len(trans), format="csc") - Q.T.tocsc())
    x = spsolve(A, e)                    # x = row of F for the start state (expected visits)
    absorb_probs = R.T @ x               # P(absorbed in each absorbing state)
    exp_time = x.sum()                   # expected number of steps before absorption
    final_size = np.array([N - states[k][0] for k in absb])   # total ever infected
    return final_size, absorb_probs, exp_time, x, trans


def distribution_over_time(states, index, P, s0, i0, T):
    """pi_{t+1} = pi_t P; returns E[I(t)], 5/95% quantiles of I(t), P(I(t) = 0)."""
    pi = np.zeros(len(states)); pi[index[(s0, i0)]] = 1.0
    I_of = np.array([i for (s, i) in states])
    PT = P.T.tocsr()
    mean, q05, q95, extinct = [], [], [], []
    for t in range(T + 1):
        pmf_I = np.bincount(I_of, weights=pi, minlength=N + 1)
        cdf = np.cumsum(pmf_I)
        mean.append(float(I_of @ pi))
        q05.append(int(np.searchsorted(cdf, 0.05)))
        q95.append(int(np.searchsorted(cdf, 0.95)))
        extinct.append(float(pmf_I[0]))
        pi = PT @ pi
    return mean, q05, q95, extinct


# =========================================================== Monte Carlo check
def simulate(N, s0, i0, lam, r, mu, dt, rng, T=1000):
    s, i, t, peak = s0, i0, 0, i0
    while i > 0 and t < T:
        c2 = rng.binomial(s, infection_prob(i, N, lam, r, dt))
        c3 = rng.binomial(i, recovery_prob(mu, dt))
        s, i, t = s - c2, i + c2 - c3, t + 1
        peak = max(peak, i)
    return N - s, t, peak


def run_scenario(name, lam, runs=20000, T=120, seed=1):
    s0, i0 = N - I0, I0
    states, index, P = step4_transition_matrix(N, lam, R_TRANS, MU, DT)
    row_sums = np.asarray(P.sum(axis=1)).ravel()
    fs, probs, exp_time, _, _ = absorbing_analysis(states, index, P, s0, i0)
    dist = np.bincount(fs, weights=probs, minlength=N + 1)          # P(final size = k)
    mean, q05, q95, extinct = distribution_over_time(states, index, P, s0, i0, T)

    rng = np.random.default_rng(seed)
    sims = np.array([simulate(N, s0, i0, lam, R_TRANS, MU, DT, rng) for _ in range(runs)])
    rho = recovery_prob(MU, DT)
    R0 = lam * R_TRANS * DT / rho
    out = dict(
        name=name, lam=lam, R0=R0, n_states=len(states), nnz=int(P.nnz),
        rows_sum_to_one=bool(np.allclose(row_sums, 1.0)),
        exact=dict(
            p_minor=float(dist[:11].sum()),            # 10 or fewer ever infected
            p_major=float(dist[50:].sum()),            # half the population or more
            mean_final=float(fs @ probs),
            mean_final_given_major=float((np.arange(N + 1)[50:] @ dist[50:]) / dist[50:].sum()) if dist[50:].sum() > 0 else None,
            exp_duration=float(exp_time),
            p_only_index=float(dist[1]),
            final_dist=[round(float(v), 6) for v in dist],
        ),
        sim=dict(
            runs=runs,
            p_minor=float((sims[:, 0] <= 10).mean()),
            p_major=float((sims[:, 0] >= 50).mean()),
            mean_final=float(sims[:, 0].mean()),
            mean_duration=float(sims[:, 1].mean()),
            p_only_index=float((sims[:, 0] == 1).mean()),
            mean_peak_given_major=float(sims[sims[:, 0] >= 50, 2].mean()) if (sims[:, 0] >= 50).any() else None,
        ),
        curve=dict(mean=[round(v, 3) for v in mean], q05=q05, q95=q95, p_extinct=[round(v, 4) for v in extinct]),
    )
    m = np.array(mean)
    out["exact"]["peak_mean_day"] = int(m.argmax()); out["exact"]["peak_mean_value"] = float(m.max())
    return out


if __name__ == "__main__":
    print(f"rho = {recovery_prob(MU, DT):.3f}/day, 1/mu = {1/MU:.2f} days")
    results = [run_scenario("baseline", LAM), run_scenario("distancing", LAM / 2)]
    for r in results:
        print(f"\n== {r['name']}: lambda={r['lam']}, R0={r['R0']:.2f}, states={r['n_states']}, "
              f"nonzeros={r['nnz']}, rows sum to 1: {r['rows_sum_to_one']}")
        for k in ["p_only_index", "p_minor", "p_major", "mean_final"]:
            print(f"  {k:14s} exact {r['exact'][k]:.4f}   sim {r['sim'][k]:.4f}")
        print(f"  duration       exact {r['exact']['exp_duration']:.2f}   sim {r['sim']['mean_duration']:.2f}")
        print(f"  mean final | major: {r['exact']['mean_final_given_major']}, peak of E[I(t)] day {r['exact']['peak_mean_day']} "
              f"= {r['exact']['peak_mean_value']:.2f}, sim mean peak|major {r['sim']['mean_peak_given_major']}")
    json.dump(results, open("results.json", "w"), indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for r, c in zip(results, ["tab:blue", "tab:orange"]):
            d = r["exact"]["final_dist"]
            ax[0].bar(np.arange(N + 1) + (0 if c == "tab:blue" else 0.4), d, width=0.4, color=c,
                      label=f"{r['name']} (R0={r['R0']:.2f})")
            t = np.arange(len(r["curve"]["mean"]))
            ax[1].plot(t, r["curve"]["mean"], color=c, lw=2, label=f"E[I(t)], {r['name']}")
            ax[1].fill_between(t, r["curve"]["q05"], r["curve"]["q95"], color=c, alpha=0.15)
        ax[0].set_yscale("log"); ax[0].set_ylim(1e-5, 1)
        ax[0].set_xlabel("total ever infected"); ax[0].set_ylabel("exact probability"); ax[0].legend()
        ax[1].set_xlabel("day"); ax[1].set_ylabel("infected I(t)"); ax[1].legend()
        fig.tight_layout(); fig.savefig("sir_covid_markov.png", dpi=130)
        print("\nSaved results.json and sir_covid_markov.png")
    except ImportError:
        pass