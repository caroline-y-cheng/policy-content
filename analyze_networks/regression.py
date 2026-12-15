"""Why these edges and weights: the effect of legislature ideology and professionalism on state->state credit,
after adjusting for the time between laws, their relative length and ballot measures.

Unit: every ordered pair of state laws that could be an edge (sender enacted no later than the receiver:
the candidate pairs in networks/{m}/scores_{m}.csv). Each law gets the features of its
state in its enactment year (data/features/features.csv):
   ideology   Shor-McCarty chamber median, mean of house and senate (NE: senate only); higher = more conservative
   squire     Squire legislative professionalism index
Terms of interest (z-scored over the pairs, so each coefficient is the change per 1 SD):
   ideology_distance            |sender ideology - receiver ideology|: do states borrow from like-minded states?
   sender_/receiver_ideology    do conservative or liberal states send / receive more?
   sender_/receiver_squire      are professional legislatures copied more / do they copy less?
Adjustments:
   gap_*                        years-between FE, effects-coded (sum to zero over the bins <1, 1-2, 2-3, 3-5, 5+
                                years; 5+ is the reference, coded -1 on every gap column)
   log_length_ratio             log(receiver words / sender words), a slope: 0 = equal-length laws
   sender_/receiver_ballot      ballot-measure FE, effects-coded: +1 ballot measure, -1 legislature (a coefficient
                                is half the ballot - legislature difference)
The intercept is the outcome for a pair with average ideology and professionalism and equal-length laws, averaged
over the gap bins and ballot statuses. Effects coding only sets what the intercept and the FE coefficients mean;
the ideology and professionalism coefficients are the same under dummy coding.
Outcomes, in percentage points:
   edge     100 if the pair is an edge of the top-K network (edges_{m}.csv), else 0   (linear probability model)
   weight   100 x the share of the receiver law credited to the sender (scores_{m}.csv; 0 for most pairs)

A second regression has one row per state law: the share of the law credited to ANRF (results/credit_split.csv, from analyze.py),
on the law's own ideology and squire (z-scored), with the same kind of adjustments as the pair regression, ANRF's
model ordinance playing the sender:
   year_*             enactment-year FE, effects-coded over 2002-05, 2006, 2007, 2008+ (2008+ is the reference). The
                      analogue of years-between: ANRF's ordinance dates from 1996, so years since it = enactment year.
                      (Years since the latest ANRF revision would not work: every law is within ~2 years of one.)
   log_length_ratio   log(state law words / words of ANRF's latest main-line version on or before the enactment
                      date: 100ord to 2004, then MO-04, the versions the networks use), a slope: 0 = equal length
   ballot             ballot-measure FE, effects-coded: +1 ballot measure, -1 legislature
The intercept is the ANRF share for a law with average ideology and professionalism, as long as the ANRF version,
averaged over the year bins and ballot statuses.

Inference. Pairs sharing a state are not independent (a state's unobserved pull as sender or receiver enters all of
its pairs), so the SE is dyadic-robust (Aronow, Samii & Assenova 2015): the CR1 cluster formula where each pair's
score is counted in the clusters of both of its states (and its own term once). For the per-law regression each law
is its own cluster (HC1-like). Uncertainty comes from a vertex bootstrap-t: resample states with replacement, keep
every pair between two drawn states, and on each resample take t* = (resampled coef - coef) / resampled SE.
   ci_low, ci_high   95% CI from the t* quantiles (need not be symmetric)
   p                 two-sided, equal-tailed: 2 x the smaller share of t* on either side of coef / se, so the
                     CI excludes 0 exactly when p < 0.05

Usage: python analyze_networks/regression.py   (from policy-content/)
Output: analyze_networks/regression/ (pairs.csv, pairs_coefficients.csv, anrf_coefficients.csv)
"""

import csv
import math
from pathlib import Path

import numpy as np

from analyze import METHODS, NET, read

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "regression"

n_bootstrap = 4000
rng = np.random.default_rng(0)

FOCUS = ["ideology_distance", "sender_ideology", "receiver_ideology", "sender_squire", "receiver_squire"]
GAP_EDGES = [1, 2, 3, 5]                                   # years between laws -> bins <1, 1-2, 2-3, 3-5, 5+
GAP_LABELS = ["gap_<1y", "gap_1-2y", "gap_2-3y", "gap_3-5y", "gap_5+y"]
ANRF_FOCUS = ["ideology", "squire"]
YEAR_EDGES = [2006, 2007, 2008]                            # enactment year -> bins 2002-05, 2006, 2007, 2008+
YEAR_LABELS = ["year_2002-05", "year_2006", "year_2007", "year_2008+"]
ANRF_VARIANTS = ("100ord", "MO-04")                        # ANRF's main line, as in build_networks/


def anrf_versions():
    """[(date 'YYYY-MM-01', log words)] of ANRF's main-line model versions, oldest first."""
    rows = read(ROOT / "data" / "models" / "model_ordinances.csv")
    return sorted((r["date"] + "-01", math.log(len(r["model_text"].split())))
                  for r in rows if r["variant"] in ANRF_VARIANTS)


def law_features():
    """state -> enactment date, ideology, squire, log words, ballot measure, log words of the latest ANRF version
    on or before enactment (states with features only)."""
    panel = {(r["state"], int(r["year"])): r for r in read(ROOT / "data" / "features" / "features.csv")}
    versions = anrf_versions()
    laws = {}
    for r in read(ROOT / "data" / "states" / "state_texts.csv"):
        f = panel[(r["state"], int(r["enacted_date"][:4]))]
        chambers = [float(f[c]) for c in ("sm_house_median", "sm_senate_median") if f[c]]
        if not chambers or not f["squire_index"]:
            print(f"  dropping {r['state']}: no features")
            continue
        laws[r["state"]] = {
            "date": r["enacted_date"], "year": int(r["enacted_date"][:4]) + int(r["enacted_date"][5:7]) / 12,
            "ideology": sum(chambers) / len(chambers), "squire": float(f["squire_index"]),
            "log_words": math.log(int(r["words"])), "ballot": int(r["ballot_measure"]),
            "anrf_log_words": [w for d, w in versions if d <= r["enacted_date"]][-1],
        }
    return laws


def pair_rows(m, laws):
    edges = {(e["sender"], e["receiver"]) for e in read(NET / m / f"edges_{m}.csv")}
    rows = []
    for r in read(NET / m / f"scores_{m}.csv"):
        s, t = r["sender"], r["receiver"]
        if s not in laws or t not in laws:   # models, DC
            continue
        S, T = laws[s], laws[t]
        gap = (np.datetime64(r["receiver_date"]) - np.datetime64(r["sender_date"])).astype(int) / 365.25
        rows.append({
            "method": m, "sender": s, "receiver": t,
            "edge": 100 * ((s, t) in edges), "weight": 100 * float(r["weight"]),
            "ideology_distance": abs(S["ideology"] - T["ideology"]),
            "sender_ideology": S["ideology"], "receiver_ideology": T["ideology"],
            "sender_squire": S["squire"], "receiver_squire": T["squire"],
            "gap_years": gap, "log_length_ratio": T["log_words"] - S["log_words"],
            "sender_ballot": S["ballot"], "receiver_ballot": T["ballot"],
        })
    return rows


def zscore(rows, key):
    x = np.array([r[key] for r in rows], dtype=float)
    return (x - x.mean()) / x.std()


def pair_design(rows):
    """Intercept, z-scored terms of interest, log length ratio, effects-coded gap and ballot FE; and column names."""
    cols, names = [np.ones(len(rows))], ["intercept"]
    for k in FOCUS:
        cols.append(zscore(rows, k)); names.append(k)
    cols.append(np.array([r["log_length_ratio"] for r in rows])); names.append("log_length_ratio")
    gap_bin = np.searchsorted(GAP_EDGES, [r["gap_years"] for r in rows], side="right")
    last = len(GAP_LABELS) - 1
    for level, label in enumerate(GAP_LABELS[:-1]):
        cols.append((gap_bin == level).astype(float) - (gap_bin == last)); names.append(label)
    for side in ("sender", "receiver"):
        cols.append(np.where([r[f"{side}_ballot"] for r in rows], 1.0, -1.0)); names.append(f"{side}_ballot")
    return np.column_stack(cols), names


def anrf_design(rows):
    """Per-law regression: intercept, z-scored ideology and squire, log length ratio to the ANRF version,
    effects-coded enactment-year and ballot FE; and column names."""
    cols, names = [np.ones(len(rows))], ["intercept"]
    for k in ANRF_FOCUS:
        cols.append(zscore(rows, k)); names.append(k)
    cols.append(np.array([r["log_words"] - r["anrf_log_words"] for r in rows])); names.append("log_length_ratio")
    year_bin = np.searchsorted(YEAR_EDGES, [int(r["date"][:4]) for r in rows], side="right")
    last = len(YEAR_LABELS) - 1
    for level, label in enumerate(YEAR_LABELS[:-1]):
        cols.append((year_bin == level).astype(float) - (year_bin == last)); names.append(label)
    cols.append(np.where([r["ballot"] for r in rows], 1.0, -1.0)); names.append("ballot")
    return np.column_stack(cols), names


def ols(X, y, nodes):
    """Coefficients and dyadic-robust CR1 SEs. nodes: (n, k) cluster labels per row (k = 2 for pairs, 1 for laws),
    labels 0..G-1. Meat = sum_g S_g S_g' - (k - 1) sum_i u_i u_i', S_g the summed scores of rows involving g."""
    bread = np.linalg.pinv(X.T @ X)
    beta = bread @ X.T @ y
    u = X * (y - X @ beta)[:, None]
    G = nodes.max() + 1
    S = np.zeros((G, X.shape[1]))
    for j in range(nodes.shape[1]):
        np.add.at(S, nodes[:, j], u)
    meat = S.T @ S - (nodes.shape[1] - 1) * u.T @ u
    V = G / (G - 1) * bread @ meat @ bread
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


def bootstrap_t(X, y, units, n_units):
    """Vertex bootstrap-t. units: (n, k) indices of each row's states in 0..n_units-1. Each draw resamples states;
    a row is kept once for every combination of drawn copies of its states (pairs need two distinct copies)."""
    beta, se = ols(X, y, units)
    k = units.shape[1]
    lookup = np.full((n_units,) * k, -1)
    lookup[tuple(units.T)] = np.arange(len(y))
    t_star = []
    for _ in range(n_bootstrap):
        draw = rng.integers(0, n_units, n_units)        # position -> original state
        if k == 1:
            rows, nodes = lookup[draw], np.arange(n_units)[:, None]
        else:
            rows = lookup[draw[:, None], draw[None, :]]  # (position p, position q) -> row of pair (draw[p], draw[q])
            p, q = np.nonzero(rows >= 0)
            rows, nodes = rows[p, q], np.column_stack([p, q])
        keep = rows >= 0
        rows, nodes = rows[keep], nodes[keep]
        _, used = np.unique(nodes, return_inverse=True)
        b, s = ols(X[rows], y[rows], used.reshape(nodes.shape))
        with np.errstate(divide="ignore", invalid="ignore"):   # a term with no variation in the draw (e.g. no
            t_star.append((b - beta) / s)                       # ballot-measure state drawn): dropped for that term
    return beta, se, np.array(t_star)


def summarise(beta, se, t_star, names, extra):
    """Equal-tailed 95% CI and the matching two-sided p (CI excludes 0 exactly when p < 0.05)."""
    out = []
    for i, term in enumerate(names):
        t = t_star[np.isfinite(t_star[:, i]), i]
        q_low, q_high = np.percentile(t, [2.5, 97.5])
        t0 = beta[i] / se[i]
        out.append({**extra, "term": term, "coef": beta[i], "se": se[i],
                    "ci_low": beta[i] - q_high * se[i], "ci_high": beta[i] - q_low * se[i],
                    "p": min(1.0, 2 * min((t >= t0).mean(), (t <= t0).mean())), "n_draws": len(t)})
    return out


def show(title, results):
    print(f"\n{title}")
    print(f"  {'term':20s}" + "".join(f"{k:>34s}" for k in dict.fromkeys(r["model"] for r in results)))
    for term in dict.fromkeys(r["term"] for r in results):
        cells = []
        for r in (r for r in results if r["term"] == term):
            star = "**" if r["p"] < 0.01 else "*" if r["p"] < 0.05 else ""
            cells.append(f"{r['coef']:8.2f}{star:2s} [{r['ci_low']:6.2f}, {r['ci_high']:6.2f}] p={r['p']:.2f}")
        print(f"  {term:20s}" + "".join(f"{c:>34s}" for c in cells))


def write(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    laws = law_features()
    index = {s: i for i, s in enumerate(laws)}

    all_pairs, pair_results = [], []
    for m in METHODS:
        rows = pair_rows(m, laws)
        all_pairs += rows
        X, names = pair_design(rows)
        units = np.array([[index[r["sender"]], index[r["receiver"]]] for r in rows])
        for outcome in ("edge", "weight"):
            y = np.array([r[outcome] for r in rows], dtype=float)
            beta, se, t_star = bootstrap_t(X, y, units, len(laws))
            pair_results += summarise(beta, se, t_star, names, {
                "model": f"{m} {outcome}", "method": m, "outcome": outcome, "n_pairs": len(rows),
                "n_states": len(laws), "mean_outcome": y.mean()})
    show("STATE -> STATE PAIRS, adjusted for years-between FE, log length ratio and ballot FE "
         "(pp; terms of interest per 1 SD), 95% vertex bootstrap-t CI", pair_results)

    split = {r["state"]: r for r in read(HERE / "results" / "credit_split.csv")}
    rows = [{**laws[s], "state": s} for s in laws]
    X, names = anrf_design(rows)
    units = np.array([[index[r["state"]]] for r in rows])
    anrf_results = []
    for m in METHODS:
        y = np.array([100 * float(split[r["state"]][f"{m}_anrf"]) for r in rows])
        beta, se, t_star = bootstrap_t(X, y, units, len(laws))
        anrf_results += summarise(beta, se, t_star, names, {
            "model": f"{m} anrf share", "method": m, "outcome": "anrf_share", "n_laws": len(rows),
            "mean_outcome": y.mean()})
    show("SHARE OF EACH STATE LAW CREDITED TO ANRF, adjusted for enactment-year FE, log length ratio to the ANRF "
         "version and ballot FE (pp; ideology and squire per 1 SD), 95% bootstrap-t CI", anrf_results)

    write("pairs", all_pairs)
    write("pairs_coefficients", pair_results)
    write("anrf_coefficients", anrf_results)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
