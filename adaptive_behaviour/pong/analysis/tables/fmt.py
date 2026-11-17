"""Number formatting shared by every table generator, so all tables print p alike."""

from __future__ import annotations

import math


def fmt_p(p: float, bound: bool = False) -> str:
    """A p-value as the journal asks for it: exact, never "<0.001".

    Values of 0.001 and above keep three decimals; smaller ones are given to two
    significant figures in scientific notation. ``bound`` marks a value that is an upper
    bound rather than an estimate (a bootstrap p at the resolution of its resample count),
    printed with a leading "<=".
    """
    prefix = "\\leq " if bound else ""
    if p >= 0.001:
        return f"${prefix}{p:.3f}$" if bound else f"{p:.3f}"
    exponent = math.floor(math.log10(p))
    mantissa = p / 10 ** exponent
    if round(mantissa, 1) >= 10:  # 9.96e-5 rounds to 10.0; carry it into the exponent
        mantissa, exponent = mantissa / 10, exponent + 1
    return f"${prefix}{mantissa:.1f}\\times10^{{{exponent}}}$"


def at_floor(p, n_boot: int):
    """True where a bootstrap p was raised to its resolution, 1 / n_boot, before correction."""
    return p <= 1 / n_boot * (1 + 1e-9)


def floor_note(n_boot: int) -> str:
    """Table note for bootstrap p-values that reached the resolution of the resampling."""
    exponent = round(math.log10(n_boot))
    return (f"With $10^{{{exponent}}}$ resamples a bootstrap $p$-value cannot fall below "
            f"$10^{{-{exponent}}}$; where it reached that limit, the corrected value is an "
            f"upper bound and is marked $\\leq$.")
