"""Estimate sequential GPU hours for EXPERIMENTS.md. No GPU required."""

import argparse

# ID, millions of input tokens, time multiplier relative to same-size Dense.
# For X01 the extension factor averages the four stages by token count.
TRIALS = [
    ("B00", 500, 1),
    ("C00", 100, 1),
    ("L01", 100, 1.5),
    ("L02", 100, 1.6),
    ("E01", 100, 1.5),
    ("E02", 100, 2),
    ("E03", 100, 2),
    ("A01", 100, 1),
    ("A02", 100, 1.5),
    ("X01/control", 100, 1),
    ("X01/extension", 100, 1.8),
    ("X02", 30, 2),
    ("K01/separate", 20, 1.5),
    ("K01/shared", 20, 1.5),
    ("C01", 100, 2),
    ("S01/base", 300, 1),
    ("S01/control", 50, 1),
    ("S01/combined", 50, 2),
]
SCREEN = {"L01", "L02", "E01", "E02", "E03", "A01", "A02"}
SIZES = {"B00": 29.8, "S01": 98.2, "F300": 303.7, "F400": 393.6, "F500": 496.4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h100", choices=["slow", "mid", "fast"])
    parser.add_argument("--tflops", type=float, help="Effective dense TFLOPS for F01")
    parser.add_argument("--gpus", type=int, default=1, help="DDP GPUs for F01 only")
    parser.add_argument(
        "--efficiency", type=float, help="DDP scaling efficiency for F01"
    )
    parser.add_argument("--overhead", type=float, default=0.15)
    parser.add_argument("--final-factor", type=float, default=1)
    parser.add_argument(
        "--tps", action="append", default=[], metavar="ID=TOKENS_PER_SEC"
    )
    args = parser.parse_args()
    # Planning scenarios, not measurements. Small runs are one GPU per trial.
    profiles = {
        "slow": (100, 200_000, 150_000),
        "mid": (175, 350_000, 250_000),
        "fast": (250, 500_000, 350_000),
    }
    defaults = {}
    if args.h100:
        speed, defaults["B00"], defaults["S01"] = profiles[args.h100]
    else:
        speed = 3
    if args.tflops is None:
        args.tflops = speed
    if args.efficiency is None:
        args.efficiency = {1: 1, 2: 0.9, 4: 0.8, 8: 0.65}.get(args.gpus)
    if args.gpus < 1 or not args.efficiency or not 0 < args.efficiency <= 1:
        parser.error("Provide a positive GPU count and --efficiency in (0, 1]")
    rates = dict(item.split("=", 1) for item in args.tps)
    rates = {**defaults, **rates}
    valid = set(SIZES) | {name for name, _, _ in TRIALS}
    if set(rates) - valid or any(float(v) <= 0 for v in rates.values()):
        parser.error("Use a known ID and a positive throughput")
    if min(args.tflops, args.final_factor) <= 0 or args.overhead < 0:
        parser.error("Invalid speed, final multiplier or overhead")

    def hours(name, tokens, factor):
        base = name.split("/")[0]
        if base not in SIZES:
            base = "B00"
        dense_rate = float(rates.get(base, args.tflops * 1e6 / (6 * SIZES[base])))
        rate = dense_rate / factor
        if name != base and name in rates:
            rate = float(rates[name])
        return tokens * 1e6 * (1 + args.overhead) / (3600 * rate)

    # Fixed time allowances for debugging and four evaluation-only runs.
    fixed = 0.5 if args.h100 else 1.5
    totals = [fixed, fixed]
    print("GPU hours               screen     full")
    for name, tokens, factor in TRIALS:
        setup = 2 / 60 if args.h100 else 0
        full = hours(name, tokens, factor)
        short = full / 5 if name in SCREEN else full
        short += setup
        full += setup
        print(f"{name:22} {short:7.2f} {full:8.2f}")
        totals[0] += short
        totals[1] += full
        if name == "L02":
            print(f"First cycle (+D00,L00) {totals[0]:7.2f} {totals[1]:8.2f}")
    print(f"Before F01 (+D00,L00)  {totals[0]:7.2f} {totals[1]:8.2f}")
    extra = 2 * sum(hours(*t) + setup for t in TRIALS if t[0] in {"C00", "C01"})
    print(f"Two extra seeds C00+C01: {extra:.2f} h")
    scale = args.gpus * args.efficiency
    print(f"F01 wall time on {args.gpus} GPU(s), assumed speedup {scale:.2f}x")
    for name, params in SIZES.items():
        if name.startswith("F"):
            duration = hours(name, params * 20, args.final_factor) / scale
            first = hours(name, 1000, args.final_factor) / scale
            print(
                f"{name}: {duration:.1f} h = {duration / 24:.1f} days, first 1B: {first:.2f} h"
            )


if __name__ == "__main__":
    main()
