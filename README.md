# Deadlock Hero Ranking with the Dominant Eigenvector

Ranking the 44 heroes of Valve's **Deadlock** with linear algebra: every hero's
strength is an entry of the **dominant (Perron) eigenvector** of a matchup
matrix built from about **6.9 million real matches**, computed with a
hand-written **power iteration**.

This repository accompanies the paper
**"Hero Strength Ranking in Deadlock Based on a Matchup Matrix Using the
Dominant Eigenvector and the Perron–Frobenius Theorem"**, written for
IF2123 Aljabar Linier dan Geometri, Teknik Informatika ITB, 2026/2027.

<p align="center">
  <img src="figures/fig3_heatmap.png" width="460" alt="Matchup matrix heatmap">
</p>

## The idea in one minute

Win rate counts every victory the same, whether it was against the strongest
hero or the weakest. Keener's method fixes this: *a hero is strong if it beats
strong heroes*.

1. For every pair of heroes, count wins `W[i,j]` and matches `M[i,j]`.
2. Build the matchup matrix `a[i,j] = (W[i,j] + 1) / (M[i,j] + 2)`, `a[i,i] = 0`.
3. The strength vector `r` must satisfy `A r = λ r`, so it is an eigenvector of `A`.
4. Every off-diagonal entry is positive, so by the **Perron–Frobenius theorem**
   there is exactly one ranking with all scores positive.
5. Find it with power iteration: `x ← A x / ‖A x‖₁` until it stops changing.

## Results

| Rank | Hero (all ranks) | Score `n·r_i` | Win rate |
|---:|---|---:|---:|
| 1 | Graves | 1.1433 | 57.11% |
| 2 | Paige | 1.1315 | 56.46% |
| 3 | Seven | 1.1248 | 56.07% |
| 4 | Rat King | 1.1107 | 55.38% |
| 5 | Haze | 1.0925 | 54.47% |

Full rankings for all, low (Initiate–Mystic) and high (Oracle–Eternus) ranks are in
[`results/ranking.csv`](results/ranking.csv).

Main findings:

* The power iteration matches `numpy.linalg.eig` to within `2.2e-16` and
  converges in **8 iterations**, because `|λ₂/λ₁| ≈ 1/(n−1) ≈ 0.023`.
* On real data the eigenvector ranking is almost identical to win rate
  (Spearman ρ = 0.999): matchmaking gives every hero nearly the same opponent mix.
* When schedules are **unbalanced**, the eigenvector ranking stays accurate
  (ρ ≈ 0.96) while win rate drops (ρ ≈ 0.80).
* Low and high ranks disagree a lot (ρ = 0.87). For example, Deadman Danny is
  11th in low ranks but 32nd in high ranks.

<p align="center">
  <img src="figures/fig7_simulation.png" width="420" alt="Simulation results">
  <img src="figures/fig6_slope.png" width="380" alt="Low vs high bracket">
</p>

## Run it

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python main.py                      # all experiments, writes results/
python main.py --bracket high       # ranking for Oracle–Eternus only
python figures.py                   # redraw the figures
python fetch_data.py                # optional: download fresh data (overwrites data/)
```

<p align="center">
  <img src="figures/fig8_terminal.png" width="520" alt="Program output">
</p>

## Use it in game

* [`results/ranking.csv`](results/ranking.csv): rank, score and win rate of every
  hero in each skill bracket. Use the bracket that matches your own rank.
* [`results/hardest_enemies.csv`](results/hardest_enemies.csv): for every hero,
  the three enemies it struggles against most.

After a new patch, edit `WINDOW` in `fetch_data.py`, run it, and run `main.py` again.

## Repository structure

```
eigenrank.py        core: matchup matrix, power iteration, rank correlation
main.py             runs the four experiments and writes results/
figures.py          draws the figures of the paper
fetch_data.py       downloads data from the Deadlock API (standard library only)
tools/              terminal screenshot helper
data/               data used in the paper (17 Nov – 17 Dec 2026 UTC)
results/            summary.json, ranking.csv, hardest_enemies.csv
figures/            figures of the paper
```

## Data source

Match statistics come from the community [Deadlock API](https://api.deadlock-api.com)
(`/v1/analytics/hero-counter-stats`). This project is not affiliated with Valve.

## Author

Fathar Atandra Denaya (13525067), Teknik Informatika, Institut Teknologi Bandung.

## References

* J. P. Keener, "The Perron–Frobenius theorem and the ranking of football teams,"
  *SIAM Review*, 35(1), 80–93, 1993.
* C. D. Meyer, *Matrix Analysis and Applied Linear Algebra*, SIAM, 2000.
