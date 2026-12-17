"""
main.py
=======
Hero Strength Ranking in Deadlock Based on a Matchup Matrix
Using the Dominant Eigenvector and the Perron-Frobenius Theorem

Runs every experiment of the paper and writes the results to ./results/.

    python main.py                 # full run (all experiments)
    python main.py --bracket high  # ranking table for one bracket only

Author : Fathar Atandra Denaya (13525067)
Course : IF2123 Aljabar Linier dan Geometri, ITB, 2026/2027
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from rich.console import Console
from rich.table import Table

from eigenrank import (build_matchup_matrix, hardest_enemies,
                       is_positive_off_diagonal, kendall_tau,
                       numpy_dominant_eigenpair, power_iteration,
                       ranks_from_scores, spearman_rho, win_rates)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
BRACKETS = {"all": "All ranks", "low": "Low (Ini-Mys)",
            "high": "High (Ora-Ete)"}
SEED = 2123                     # course code, used as the random seed

console = Console(width=104, record=True)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_heroes():
    with open(os.path.join(DATA, "heroes.json"), encoding="utf-8") as f:
        heroes = json.load(f)
    heroes.sort(key=lambda h: h["id"])
    return [h["id"] for h in heroes], [h["name"] for h in heroes]


def load_counters(bracket: str, ids: list[int]):
    """Return W (wins) and M (matches) as n x n arrays."""
    pos = {hid: k for k, hid in enumerate(ids)}
    n = len(ids)
    W, M = np.zeros((n, n)), np.zeros((n, n))
    with open(os.path.join(DATA, f"counters_{bracket}.json"),
              encoding="utf-8") as f:
        for row in json.load(f):
            i, j = pos.get(row["hero_id"]), pos.get(row["enemy_hero_id"])
            if i is None or j is None or i == j:
                continue
            W[i, j] = row["wins"]
            M[i, j] = row["matches_played"]
    return W, M


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def rank_bracket(bracket, ids, names):
    W, M = load_counters(bracket, ids)
    A = build_matchup_matrix(W, M)
    pi = power_iteration(A, tol=1e-12)
    lam_np, v_np, eigvals, secs_np = numpy_dominant_eigenpair(A)
    wr = win_rates(W, M)
    r = pi.eigenvector
    return {
        "bracket": bracket, "W": W, "M": M, "A": A, "pi": pi, "r": r,
        "lam_np": lam_np, "v_np": v_np, "eigvals": eigvals,
        "secs_np": secs_np, "wr": wr,
        "rank_eig": ranks_from_scores(r), "rank_wr": ranks_from_scores(wr),
        "spearman": spearman_rho(r, wr), "kendall": kendall_tau(r, wr),
        "pair_matches": int(M.sum() // 2),
        "positive": is_positive_off_diagonal(A),
    }


def worked_example(res, names, picks=("Graves", "Seven", "Mina", "Mirage")):
    """4 x 4 example for Section IV of the paper (3 power iterations)."""
    k = [names.index(p) for p in picks]
    W, M = res["W"][np.ix_(k, k)], res["M"][np.ix_(k, k)]
    A = np.round(build_matchup_matrix(W, M), 3)   # rounded like the paper
    x = np.full(4, 0.25)
    steps = [{"k": 0, "x": x.tolist(), "lambda": None}]
    for it in range(1, 4):
        y = A @ x
        lam = y.sum()
        x = y / lam
        steps.append({"k": it, "y": y.tolist(), "lambda": lam,
                      "x": x.tolist()})
    exact = power_iteration(A, tol=1e-14)
    eig = np.sort(np.real(np.linalg.eigvals(A)))[::-1]
    return {"heroes": list(picks), "W": W.astype(int).tolist(),
            "M": M.astype(int).tolist(), "A": A.tolist(), "steps": steps,
            "exact_lambda": exact.eigenvalue,
            "exact_r": exact.eigenvector.tolist(),
            "eigenvalues": eig.tolist()}


def schedule_bias_experiment(W, M, beta_values=(0.0, 0.5, 1.0, 1.5),
                             base=200, trials=200, seed=SEED):
    """Monte-Carlo test: which method survives an unbalanced schedule?

    The true win probability of i against j is p_ij = W_ij / M_ij from the
    full data, and the true ordering is the full-data win rate. Every hero
    gets a random schedule group g_i in {-1, +1} and the number of matches
    between i and j is proportional to exp(beta*(g_i z_j + g_j z_i)/2),
    where z is the standardised true strength. With beta > 0 a hero of
    group +1 meets strong enemies more often (a "hard schedule") and a hero
    of group -1 meets weak enemies more often. Results are then sampled
    from a binomial distribution and both methods are compared with the
    true ordering.
    """
    rng = np.random.default_rng(seed)
    n = W.shape[0]
    P = W / np.where(M > 0, M, 1)
    truth = win_rates(W, M)
    z = (truth - truth.mean()) / truth.std()
    iu = np.triu_indices(n, 1)
    rows = []
    for beta in beta_values:
        sp_e, sp_w, kt_e, kt_w, wins = [], [], [], [], 0
        for _ in range(trials):
            g = rng.choice([-1.0, 1.0], n)
            S = np.exp(beta * (np.outer(g, z) + np.outer(z, g)) / 2)
            m = np.zeros((n, n), dtype=int)
            m[iu] = np.rint(base * S[iu] / S[iu].mean()).astype(int)
            m = m + m.T
            w = np.zeros((n, n))
            wu = rng.binomial(m[iu], P[iu])
            w[iu], w[(iu[1], iu[0])] = wu, m[iu] - wu
            r = power_iteration(build_matchup_matrix(w, m), tol=1e-10)
            wr = w.sum(1) / m.sum(1)
            se, sw = spearman_rho(r.eigenvector, truth), spearman_rho(wr, truth)
            sp_e.append(se)
            sp_w.append(sw)
            kt_e.append(kendall_tau(r.eigenvector, truth))
            kt_w.append(kendall_tau(wr, truth))
            wins += se > sw
        rows.append({"beta": beta, "spearman_eig": float(np.mean(sp_e)),
                     "spearman_wr": float(np.mean(sp_w)),
                     "kendall_eig": float(np.mean(kt_e)),
                     "kendall_wr": float(np.mean(kt_w)),
                     "eig_better_share": wins / trials})
    return rows


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------
def ranking_table(res, names, top=None, title=None):
    order = np.argsort(-res["r"])
    if top:
        order = order[:top]
    n = len(names)
    t = Table(title=title, header_style="bold cyan", title_style="bold")
    t.add_column("Rank", justify="right")
    t.add_column("Hero")
    t.add_column("Score n*r_i", justify="right")
    t.add_column("Win rate", justify="right")
    t.add_column("WR rank", justify="right")
    t.add_column("Shift", justify="right")
    for i in order:
        shift = int(res["rank_wr"][i] - res["rank_eig"][i])
        s = f"[green]+{shift}[/]" if shift > 0 else (
            f"[red]{shift}[/]" if shift < 0 else "0")
        t.add_row(str(res["rank_eig"][i]), names[i], f"{n * res['r'][i]:.4f}",
                  f"{100 * res['wr'][i]:.2f}%", str(res["rank_wr"][i]), s)
    return t


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--bracket", choices=list(BRACKETS), default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--save-svg", default=None,
                    help="also save the console output as an SVG image")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    ids, names = load_heroes()
    n = len(names)
    with open(os.path.join(DATA, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)

    console.rule("[bold]Deadlock Hero Ranking - Dominant Eigenvector "
                 "(Keener's method)")
    console.print(f"Heroes: [bold]{n}[/]   Source: deadlock-api.com")
    console.print(f"Data window (UTC): {meta['window_utc'][0]} -> "
                  f"{meta['window_utc'][1]}")

    brackets = [args.bracket] if args.bracket else list(BRACKETS)
    results = {b: rank_bracket(b, ids, names) for b in brackets}

    # ---- Experiment 1: power iteration vs numpy.linalg.eig -------------
    if args.bracket:                     # one bracket: vertical layout
        res = results[args.bracket]
        pi = res["pi"]
        t = Table(title="Experiment 1 - Manual power iteration vs "
                        "numpy.linalg.eig", header_style="bold cyan")
        t.add_column("Quantity")
        t.add_column(BRACKETS[args.bracket], justify="right")
        for k, v in [
                ("Pair encounters", f"{res['pair_matches']:,}"),
                ("All off-diagonal a_ij > 0", "yes" if res["positive"] else "NO"),
                ("lambda_1 (power iteration)", f"{pi.eigenvalue:.10f}"),
                ("lambda_1 (numpy.linalg.eig)", f"{res['lam_np']:.10f}"),
                ("|lambda_2 / lambda_1|",
                 f"{abs(res['eigvals'][1]) / abs(res['eigvals'][0]):.4f}"),
                ("Iterations (tol 1e-12)", str(pi.iterations)),
                ("max |r_PI - r_numpy|",
                 f"{np.max(np.abs(pi.eigenvector - res['v_np'])):.1e}")]:
            t.add_row(k, v)
        console.print(t)
    t = Table(title="Experiment 1 - Manual power iteration vs "
                    "numpy.linalg.eig", header_style="bold cyan")
    for col in ["Bracket", "Encounters", "A>0 off-diag", "lambda_1 (PI)",
                "lambda_1 (numpy)", "|l2/l1|", "Iter.", "max|r_PI - r_np|"]:
        t.add_column(col, justify="right")
    for b, res in results.items():
        pi = res["pi"]
        ratio = abs(res["eigvals"][1]) / abs(res["eigvals"][0])
        t.add_row(BRACKETS[b], f"{res['pair_matches']:,}",
                  "yes" if res["positive"] else "NO",
                  f"{pi.eigenvalue:.6f}", f"{res['lam_np']:.6f}",
                  f"{ratio:.4f}", str(pi.iterations),
                  f"{np.max(np.abs(pi.eigenvector - res['v_np'])):.1e}")
    if not args.bracket:
        console.print(t)

    # ---- Experiment 2: ranking tables ---------------------------------
    for b, res in results.items():
        console.print(ranking_table(
            res, names, top=args.top,
            title=f"Experiment 2 - Top {args.top} heroes ({BRACKETS[b]})"))
        console.print(f"  Spearman rho(eigen, win rate) = "
                      f"[bold]{res['spearman']:.4f}[/]   Kendall tau = "
                      f"[bold]{res['kendall']:.4f}[/]")

    if args.bracket is None:
        # ---- Experiment 3: low vs high bracket -------------------------
        lo, hi = results["low"], results["high"]
        console.print(f"\nExperiment 3 - Low vs high bracket: Spearman rho = "
                      f"[bold]{spearman_rho(lo['r'], hi['r']):.4f}[/], "
                      f"Kendall tau = [bold]{kendall_tau(lo['r'], hi['r']):.4f}[/]")
        diff = lo["rank_eig"] - hi["rank_eig"]
        for label, order in [("climb in high ranks", np.argsort(diff)[::-1][:5]),
                             ("drop in high ranks", np.argsort(diff)[:5])]:
            console.print(f"  Heroes that {label}: " + ", ".join(
                f"{names[i]} ({lo['rank_eig'][i]}->{hi['rank_eig'][i]})"
                for i in order))

        # ---- Experiment 4: schedule-bias simulation --------------------
        console.print("\nExperiment 4 - Unbalanced schedule simulation "
                      "(200 trials per beta, ~200 matches per pair) ...")
        sim = schedule_bias_experiment(results["all"]["W"], results["all"]["M"])
        t = Table(header_style="bold cyan")
        for col in ["beta", "Spearman eigen", "Spearman win rate",
                    "Kendall eigen", "Kendall win rate", "eigen better"]:
            t.add_column(col, justify="right")
        for row in sim:
            t.add_row(f"{row['beta']:.1f}", f"{row['spearman_eig']:.3f}",
                      f"{row['spearman_wr']:.3f}", f"{row['kendall_eig']:.3f}",
                      f"{row['kendall_wr']:.3f}",
                      f"{100 * row['eig_better_share']:.0f}%")
        console.print(t)

        # ---- Worked example + files -----------------------------------
        ex = worked_example(results["all"], names)
        summary = {
            "n_heroes": n, "window_utc": meta["window_utc"],
            "brackets": {b: {
                "pair_matches": r["pair_matches"],
                "lambda_power_iteration": r["pi"].eigenvalue,
                "lambda_numpy": r["lam_np"],
                "lambda2_abs": float(abs(r["eigvals"][1])),
                "ratio_l2_l1": float(abs(r["eigvals"][1]) / abs(r["eigvals"][0])),
                "iterations": r["pi"].iterations,
                "max_abs_diff": float(np.max(np.abs(r["pi"].eigenvector - r["v_np"]))),
                "a_min": float(r["A"][r["A"] > 0].min()),
                "a_max": float(r["A"].max()),
                "spearman_vs_wr": r["spearman"], "kendall_vs_wr": r["kendall"],
                "history": r["pi"].history,
            } for b, r in results.items()},
            "low_vs_high": {"spearman": spearman_rho(lo["r"], hi["r"]),
                            "kendall": kendall_tau(lo["r"], hi["r"])},
            "schedule_bias": sim, "worked_example": ex,
        }
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=float)

        header = ["hero"]
        for b in BRACKETS:
            header += [f"{b}_rank_eig", f"{b}_score", f"{b}_winrate",
                       f"{b}_rank_wr"]
        rows = []
        for i in np.argsort(-results["all"]["r"]):
            row = [names[i]]
            for b in BRACKETS:
                r = results[b]
                row += [r["rank_eig"][i], round(n * r["r"][i], 5),
                        round(100 * r["wr"][i], 3), r["rank_wr"][i]]
            rows.append(row)
        write_csv(os.path.join(OUT, "ranking.csv"), header, rows)

        A = results["all"]["A"]
        write_csv(os.path.join(OUT, "hardest_enemies.csv"),
                  ["hero", "enemy_1", "A_1", "enemy_2", "A_2", "enemy_3", "A_3"],
                  [[names[i]] + sum([[names[j], round(A[i, j], 4)]
                                     for j in hardest_enemies(A, i)], [])
                   for i in range(n)])
        console.print(f"\nSaved results/summary.json, results/ranking.csv and "
                      f"results/hardest_enemies.csv")
    if args.save_svg:
        console.save_svg(args.save_svg, title="python main.py")


if __name__ == "__main__":
    main()
