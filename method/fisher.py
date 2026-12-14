"""Two-sided unadjusted Fisher tests for the escape counts in appendix Table A2."""
from scipy.stats import fisher_exact

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("escaped", type=int, nargs=2, help="OrbitA and baseline escape counts")
    parser.add_argument("--runs", type=int, default=16, help="runs per method")
    args = parser.parse_args()
    if args.runs < 1 or any(x < 0 or x > args.runs for x in args.escaped):
        parser.error("Counts must be between zero and the positive run count")
    print(fisher_exact([[x, args.runs - x] for x in args.escaped], alternative="two-sided").pvalue)
