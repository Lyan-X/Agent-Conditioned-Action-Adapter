"""Illustrative exact McNemar power for independent paired scene outcomes."""
import argparse
import json
import math
from pathlib import Path


def power_table(nmax=700, alpha=0.05):
    lf = [0.0]
    for i in range(1, nmax + 1):
        lf.append(lf[-1] + math.log(i))

    def binom(n, k, p):
        if p == 0:
            return float(k == 0)
        if p == 1:
            return float(k == n)
        return math.exp(lf[n] - lf[k] - lf[n-k] + k * math.log(p) + (n-k) * math.log1p(-p))

    def assess(delta, discordance):
        q = (discordance + delta) / (2 * discordance)
        conditional = [0.0]
        max_size = 0.0
        for m in range(1, nmax + 1):
            tail = alt = size = 0.0
            for k in range(m // 2 + 1):
                tail += binom(m, k, 0.5)
                if 2 * tail > alpha + 1e-12:
                    break
                alt += binom(m, k, q) + binom(m, m-k, q)
                size += 2 * binom(m, k, 0.5)
            conditional.append(alt)
            max_size = max(max_size, size)
        if max_size > alpha + 1e-9:
            raise ArithmeticError("Conditional test exceeds alpha")
        at8 = at30 = n80 = None
        for n in range(1, nmax + 1):
            power = sum(binom(n, m, discordance) * conditional[m] for m in range(1, n+1))
            if n == 8:
                at8 = power
            if n == 30:
                at30 = power
            if n80 is None and power >= 0.8:
                n80 = n
        return {"delta": delta, "discordance": discordance, "power_8": at8,
                "power_30": at30, "first_n_power_80": n80}

    return [assess(delta, d) for delta in (0.1, 0.2) for d in (0.2, 0.4, 0.6)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {"scope": "Illustrative planning assumptions, not measured effects",
              "test": "two-sided exact McNemar, alpha 0.05, target power 0.8",
              "independent_scene_pairs": True, "records": power_table()}
    with Path(args.output).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
