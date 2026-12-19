"""Compare PPO vs random vs baseline across seeds, with a significance test.

Reads two final_results.csv files (one from the PPO sweep, one from the random
sweep), lines them up by (dataset, seed) and reports, per dataset:

  * mean +/- std of test_macro_f1 for PPO, random and baseline
  * the paired difference PPO - baseline and PPO - random, seed by seed
  * a Wilcoxon signed-rank test on each paired difference

Usage (from the project root):
    python compare_results.py
    python compare_results.py --ppo results/ppo_10/final_results.csv --random results/random_10/final_results.csv
"""
import argparse
import csv
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ppo", default=os.path.join("results", "ppo_10", "final_results.csv"))
    p.add_argument("--random", action="append", default=None,
                   help="path to a random-sweep csv; repeat the flag for several files")
    p.add_argument("--out", default="comparison.txt")
    return p.parse_args()


def read_rows(path):
    if not os.path.exists(path):
        raise SystemExit(f"file not found: {path}")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def fnum(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def wilcoxon(diffs):
    try:
        from scipy.stats import wilcoxon as _w
    except ImportError:
        return None
    nz = [d for d in diffs if d != 0]
    if len(nz) < 2:
        return None
    try:
        return float(_w(nz).pvalue)
    except Exception:
        return None


def verdict(p):
    if p is None:
        return "cannot compute p (need more seeds, or scipy missing)"
    if p < 0.05:
        return "significant (p < 0.05)"
    if p < 0.10:
        return "borderline, not significant at 0.05"
    return "not significant"


def main():
    args = parse_args()
    ppo = read_rows(args.ppo)
    if not args.random:
        args.random = [
            os.path.join("results", "random_10", "final_results.csv"),
            os.path.join("results", "random_diab_extra", "final_results.csv"),
        ]
    rnd = []
    for spec in args.random:
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if not os.path.exists(part):
                print(f"[skip] not found: {part}")
                continue
            rnd.extend(read_rows(part))

    ppo_by = {(r["dataset"], int(r["seed"])): r for r in ppo}
    rnd_by = {(r["dataset"], int(r["seed"])): r for r in rnd}

    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    for dataset in sorted({d for d, _ in ppo_by}):
        seeds = sorted(s for d, s in ppo_by if d == dataset)
        out("=" * 52)
        out(f"{dataset}  ({len(seeds)} seeds)")
        out("=" * 52)

        ppo_v, base_v, rnd_v, paired = [], [], [], []
        for s in seeds:
            row = ppo_by[(dataset, s)]
            p = fnum(row, "test_macro_f1")
            b = fnum(row, "baseline_test_macro_f1")
            if p is None:
                continue
            ppo_v.append(p)
            if b is not None:
                base_v.append(b)
            r_row = rnd_by.get((dataset, s))
            r = fnum(r_row, "test_macro_f1") if r_row else None
            if r is not None:
                rnd_v.append(r)
            paired.append((s, p, b, r))

        out(f"PPO       {mean(ppo_v):.4f} +/- {std(ppo_v):.4f}   (n={len(ppo_v)})")
        if base_v:
            out(f"baseline  {mean(base_v):.4f} +/- {std(base_v):.4f}   (n={len(base_v)})")
        if rnd_v:
            out(f"random    {mean(rnd_v):.4f} +/- {std(rnd_v):.4f}   (n={len(rnd_v)})")
        out()

        out("seed   PPO     baseline  random    PPO-base  PPO-random")
        for s, p, b, r in paired:
            db = f"{p - b:+.4f}" if b is not None else "   -   "
            dr = f"{p - r:+.4f}" if r is not None else "   -   "
            out(f"{s:<6} {p:<7.4f} {('%.4f' % b) if b is not None else '  -   ':<9} "
                f"{('%.4f' % r) if r is not None else '  -   ':<9} {db:<9} {dr}")
        out()

        for label, idx in (("PPO vs baseline", 2), ("PPO vs random", 3)):
            diffs = [p - v for _, p, b, r in paired for v in [ (b if idx == 2 else r) ] if v is not None]
            if len(diffs) < 2:
                continue
            wins = sum(1 for d in diffs if d > 0)
            ties = sum(1 for d in diffs if d == 0)
            losses = sum(1 for d in diffs if d < 0)
            p = wilcoxon(diffs)
            out(f"{label}: mean diff {mean(diffs):+.4f}   "
                f"wins {wins} / ties {ties} / losses {losses}")
            if p is not None:
                out(f"  Wilcoxon signed-rank p = {p:.4f}   {verdict(p)}")
            else:
                out(f"  {verdict(p)}")
            out()

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
