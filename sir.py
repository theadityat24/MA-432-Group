import numpy as np
from math import comb
import math

# Based on the SIR Markov chain in Yaesoubi & Cohen (2011), Section 4.2

class SIR:
    def __init__(self, mu_I, r, lambda_q, N, delta_t):
        # parameter for rho in p_R
        self.mu_I = mu_I  

        # parameter for q
        self.lambda_q = lambda_q

        # probability that a susceptible person becomes infected upon contact with an infectious individual.
        # assumed to be constant
        self.r = r
        self.N = N # total population
        self.delta_t = delta_t

        # state is (X_S, X_I), where X_S + X_I <= N
        self.state_space = []
        for s in range(self.N+1):
            for i in range(self.N-s+1):
                self.state_space.append((s,i))
        # row/column number of each state in the transition matrix
        self.index = {state: k for k, state in enumerate(self.state_space)}

    def beta(self, X_I):
        # probability that the next interaction of a random susceptible person is with an infectious person.
        # assumed to be uniform
        return (X_I)/self.N

    def q(self, X_I):
        # overall probability that a susceptible person becomes infected
        return 1-np.exp(-1*self.lambda_q*self.delta_t*self.beta(X_I)*self.r)
   
    def rho(self):
        # probability an infected person recovers by the next time step
        return 1 - np.exp(-1 * self.mu_I * self.delta_t)

    def p_I(self, i, X_S, X_I):
        # probability of i people becoming infected in the next time step given X_S and X_I
        if X_S == self.N or X_I == 0:
            if i == 0:
                return 1
            return 0
       
        q = self.q(X_I)
        if i >= 0 and i <= X_S:
            return comb(X_S, i) * q**i * (1-q)**(X_S - i)
        return 0

    def p_R(self, r, X_S, X_I):
        # probability that r people become removed given X_S and X_I
        # (here r is the number of recoveries, not the transmission probability self.r)

        if X_I == 0:
            if r == 0:
                return 1
            return 0

        # rho := probability an infected recovers by the next time step
        rho = 1-np.exp(-1*self.mu_I*self.delta_t)
        if r >= 0 and r <= X_I:
            return comb(X_I, r)*rho**r*(1-rho)**(X_I-r)
        return 0

    def p(self, X_S, X_I, x_S, x_I):
        # transition probability starting from (X_S,X_I) and moving to (x_s, x_i)
        if x_S >= 0 and x_S <= X_S and (x_S+x_I) >= X_S and (x_S+x_I) <= (X_S+X_I):
            return self.p_I(X_S-x_S, X_S, X_I)*self.p_R(X_S+X_I-x_S-x_I, X_S, X_I)
        return 0

    def p_matrix(self):
        n = len(self.state_space)
        P = np.zeros((n,n))
        for i, (X_S, X_I) in enumerate(self.state_space):
            for j, (x_S, x_I) in enumerate(self.state_space):
                P[i,j] = self.p(X_S,X_I,x_S,x_I)
        return P

    def R0(self):
        # reproduction number of the discrete chain: infections per step / P(recover per step)
        return self.lambda_q * self.r * self.delta_t / self.rho()

    def step(self, X_S, X_I, rng):
        # one random transition: draw the two driving events and apply them
        c_I = rng.binomial(X_S, self.q(X_I))
        c_R = rng.binomial(X_I, self.rho())
        return X_S - c_I, X_I + c_I - c_R
   

# -----Analysis--------
def distribution_over_time(model, P, start, T):
    """
    pi_{t+1} = pi_t P, starting from the start state, for T steps.
    Returns, for each day t: E[X_I(t)], the 95th percentile of X_I(t) and P(X_I(t) = 0),
    plus the distribution at the last day.
    """
    pi = np.zeros(len(model.state_space))
    pi[model.index[start]] = 1.0
    I_of = np.array([i for (s, i) in model.state_space])
    mean, q95, p_over = [], [], []
    for t in range(T + 1):
        pmf_I = np.bincount(I_of, weights=pi, minlength=model.N + 1)
        mean.append(float(I_of @ pi))
        # 95th percentile: the first value of X_I where the cumulative probability reaches 0.95
        q95.append(int(np.searchsorted(np.cumsum(pmf_I), 0.95)))
        p_over.append(float(pmf_I[0]))
        if t < T:
            pi = pi @ P
    return np.array(mean), np.array(q95), np.array(p_over), pi


def final_size_and_duration(model, pi_end, p_over):
    """
    After enough days almost all probability sits on states with X_I = 0 (outbreak over),
    so pi_end gives the final outbreak size: final size = N - X_S.
    Expected duration = sum over t of P(outbreak still going on day t) = sum of (1 - P(X_I(t) = 0)).
    """
    S_of = np.array([s for (s, i) in model.state_space])
    over = np.array([i == 0 for (s, i) in model.state_space])
    dist = np.bincount(model.N - S_of[over], weights=pi_end[over], minlength=model.N + 1)
    duration = float(np.sum(1 - p_over))
    still_going = float(1 - pi_end[over].sum())   # probability not yet absorbed (should be ~0)
    return dist, duration, still_going


def slowest_decay(model, P):
    """
    Each transition keeps X_S the same or lowers it, and when X_S stays the same X_I cannot rise.
    So with states ordered by (X_S, X_I), Q is triangular and its eigenvalues are its diagonal
    entries P[(s,i) -> (s,i)] = (1-q)^s (1-rho)^i. The largest one sets how fast
    P(outbreak still going) shrinks in the long run.
    """
    trans = [k for k, (s, i) in enumerate(model.state_space) if i > 0]
    diag = np.diag(P)[trans]
    k = trans[int(np.argmax(diag))]
    return float(diag.max()), model.state_space[k]


def simulate(model, start, rng, T=1000):
    # run one random outbreak day by day until nobody is infected (or T days pass)
    s, i, t, peak = start[0], start[1], 0, start[1]
    while i > 0 and t < T:
        s, i = model.step(s, i, rng)
        t += 1
        peak = max(peak, i)
    return model.N - s, t, peak     # total ever infected, duration, peak


# =================run our two COVID scenarios (baseline and distancing)
def run_scenario(name, lambda_q, N=100, I0=1, runs=20000, T=120, T_end=400, seed=1):
    # rho = 1 - exp(-log(1.25)) = 0.2, so people are sick 1/rho = 5 days on average;
    # with r = 0.05 and lambda = 10 (baseline), R0 = lambda * r / rho = 2.5
    model = SIR(mu_I=math.log(1.25), r=0.05, lambda_q=lambda_q, N=N, delta_t=1.0)
    start = (N - I0, I0)
    P = model.p_matrix()
    mean, q95, p_over, pi_end = distribution_over_time(model, P, start, T_end)
    dist, duration, still_going = final_size_and_duration(model, pi_end, p_over)
    mean, q95 = mean[:T + 1], q95[:T + 1]       # first T days for the plot
    decay, decay_state = slowest_decay(model, P)

    rng = np.random.default_rng(seed)
    sims = np.array([simulate(model, start, rng) for _ in range(runs)])
    size, dur, peak = sims[:, 0], sims[:, 1], sims[:, 2]
    major = size >= 50

    print(f"\n== {name}: lambda = {lambda_q}, R0 = {model.R0():.2f}, {len(model.state_space)} states, "
          f"rows sum to 1: {np.allclose(P.sum(1), 1)}")
    rows = [("P(nobody else infected)", dist[1], (size == 1).mean()),
            ("P(10 or fewer infected)", dist[:11].sum(), (size <= 10).mean()),
            ("P(50 or more infected)", dist[50:].sum(), major.mean()),
            ("Expected number infected", np.arange(N + 1) @ dist, size.mean()),
            ("Expected duration (days)", duration, dur.mean())]
    print(f"  {'quantity':28s}{'exact':>10s}{'simulated':>12s}")
    for label, exact, sim in rows:
        print(f"  {label:28s}{exact:10.4f}{sim:12.4f}")
    if dist[50:].sum() > 0:
        print(f"  mean final size given >= 50 infected: {(np.arange(50, N + 1) @ dist[50:]) / dist[50:].sum():.1f}")
    if major.any():
        print(f"  mean peak given >= 50 infected (simulated): {peak[major].mean():.1f}")
    print(f"  E[X_I(t)] peaks on day {mean.argmax()} at {mean.max():.2f}; "
          f"95th percentile peaks at {q95.max()} on day {q95.argmax()}")
    print(f"  P(outbreak over) by day 30: {p_over[30]:.3f}, by day 60: {p_over[60]:.3f}")
    print(f"  slowest decay rate: {decay:.3f} at state {decay_state}")
    print(f"  P(outbreak still going on day {T_end}): {still_going:.1e}")
    return dict(name=name, R0=model.R0(), dist=dist, mean=mean, q95=q95)


if __name__ == "__main__":
    results = [run_scenario("baseline", 10.0), run_scenario("distancing", 5.0)]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit
    colors = ["tab:blue", "tab:orange"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in range(len(results)):
        res = results[k]
        c = colors[k]
        label = res["name"] + " (R0 = " + str(round(res["R0"], 2)) + ")"

        # left: final size distribution, dots on a log scale so both scenarios are visible
        sizes = np.arange(len(res["dist"]))
        keep = res["dist"] > 1e-6          # skip sizes with essentially zero probability
        ax[0].plot(sizes[keep], res["dist"][keep], "o-", ms=3, lw=1, color=c, label=label)

        # right: average number infectious, plus the 95th percentile (dashed)
        days = np.arange(len(res["mean"]))
        ax[1].plot(days, res["mean"], color=c, lw=2, label="average, " + res["name"])
        ax[1].plot(days, res["q95"], color=c, lw=1.5, ls="--", label="95th percentile, " + res["name"])

    ax[0].set_yscale("log"); ax[0].set_ylim(1e-6, 1)
    ax[0].set_xlabel("total number ever infected"); ax[0].set_ylabel("probability (log scale)"); ax[0].legend()
    ax[1].set_xlim(0, 80); ax[1].set_xlabel("day"); ax[1].set_ylabel("number infectious"); ax[1].legend()
    fig.tight_layout(); fig.savefig("sir_results.png", dpi=130)
    print("\nSaved sir_results.png")