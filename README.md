# The semidefinite relaxation at the maximum-likelihood signs in Gaussian Z2 synchronization

Zenodo: [doi:10.5281/zenodo.25627206](https://doi.org/10.5281/zenodo.25627206) (all versions).

Yitzchak Shmalo

One observes A = zz' - I + sigma W with z in {-1,1}^n and Gaussian noise W, and the maximum-likelihood estimate x
maximizes x'Ax over sign vectors. The paper determines when the standard semidefinite relaxation is tight, that is, when
its value is attained at xx'. Let p = Phi(-sqrt(n-1)/sigma) and suppose that (n-1)/(2 sigma^2 log n) tends to a > 1/2.

- If np -> 0 the relaxation is tight with high probability, and if np -> infinity it is not.
- If np -> lambda, the probability of tightness tends to exp(-lambda (e - 1/e)). The excess of the relaxation over the
  maximum of x'Ax, divided by sigma^2, converges in law to an explicit sum over a Poisson process, and the leading
  eigenvector of every solution still rounds to x or -x.
- The probability of tightness is also given up to an error O((log n)^(-3)).
- With the triangle inequalities added, the relaxation is tight with high probability for every a > 1/2.

The Poisson limit for the planted signs z is due to Campbell, Luh, O'Rourke, Arenas-Velilla and Perez-Abreu (2025).

## Contents

- `paper.tex`, [`paper.pdf`](paper.pdf): the paper.
- `code/window_law.py`: the simulations and the finite-size formulas.
- `data/excess_n200_*.csv`, `data/excess_n400_*.csv`, `data/matrices_n800_*.csv`: one row for each simulated matrix. The
  columns are described at the top of the program.
- `data/summary.txt`: the averages in Table 1.
- `data/formulas.txt`: the limit law and the finite-size formulas, used in Figure 1.

## Running the program

Python 3 with NumPy is needed.

```
cd code
python window_law.py summary ../data/*.csv
python window_law.py formulas 0.5 100 200 400 800 3000 1e4 1e5 1e6 1e8 1e10 1e12
python window_law.py excess 200 0.5 60 1
python window_law.py matrices 800 0.5 60 1
```

The first two commands print `summary.txt` and `formulas.txt`; the file pattern in the first one is expanded by a Unix
shell. The last two draw new matrices for 60 seconds with seed 1.
