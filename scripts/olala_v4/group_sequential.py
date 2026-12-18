"""Preregistered one-sided primary design. All units are paired prompts."""

from functools import lru_cache
import math
from statistics import NormalDist

import numpy as np

from common import EXCESS, STRATA, layout, require

ALPHA, POWER = .05, .80
NORMAL = NormalDist()
Z95 = NORMAL.inv_cdf(1 - ALPHA)
FIXED_DRIFT = Z95 + NORMAL.inv_cdf(POWER)
TIERS = ("32k", "8k", "4k", "short")
# Integrate the standardised Brownian process, retaining only paths still at risk.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(96)


def tier(length):
    return 0 if length >= 31745 else 1 if length >= 8192 else 2 if length >= 4096 else 3


def batches(prompts):
    groups = [[] for _ in TIERS]
    for name in sorted(prompts, key=lambda k: (-len(prompts[k]["prompt"]), k)):
        groups[tier(len(prompts[name]["prompt"]))].append(name)
    return groups


def sf(x):
    return .5 * math.erfc(x / math.sqrt(2))


def spending(t):
    """Lan-DeMets O'Brien-Fleming spending (rho=1), on one efficacy tail."""
    return ALPHA if t == 1 else 2 * sf(NORMAL.inv_cdf(1 - ALPHA / 2) / math.sqrt(t))


def propagate(previous, t, lo, hi):
    """Unnormalised surviving mass at quadrature nodes in [lo, hi]."""
    lo, hi = max(-12., lo), min(12., hi)
    x = (lo + hi) / 2 + NODES * ((hi - lo) / 2)
    if previous is None:
        density = np.exp(-.5 * x**2)
    else:
        past, y, mass = previous
        rho = math.sqrt(past / t)
        scale = math.sqrt(1 - past / t)
        residual = (x[:, None] - rho * y) / scale
        density = (np.exp(-.5 * residual**2) @ mass) / scale
    return t, x, density * WEIGHTS * ((hi - lo) / (2 * math.sqrt(2 * math.pi)))


def crossing(previous, t, boundary):
    if previous is None:
        return sf(boundary)
    past, y, mass = previous
    scale = math.sqrt(1 - past / t)
    cuts = (boundary - math.sqrt(past / t) * y) / scale
    return float(mass @ np.array([sf(z) for z in cuts]))


def efficacy(times):
    """Spend only the *new* alpha among survivors. Never recycle futility alpha."""
    previous, spent = None, 0.
    for t in times:
        cumulative = spending(t)
        increment = cumulative - spent
        # An underflowed spend disables efficacy at this look. In extreme tails
        # the marginal normal quantile is conservative and avoids grid error.
        b = -NORMAL.inv_cdf(increment) if increment > 0 else None
        if previous is not None and b is not None and b < 10:
            lo, hi = 0., b
            for _ in range(50):
                mid = (lo + hi) / 2
                if crossing(previous, t, mid) > increment:
                    lo = mid
                else:
                    hi = mid
            b = hi
        yield dict(information=t, alpha_spent=cumulative, alpha_increment=increment,
                   efficacy_z=b, futility_z=-Z95 if t < 1 else None)
        previous = propagate(previous, t, -12., b if b is not None else 12.)
        spent = cumulative


def confirmation_power(looks, drift):
    """Probability of surviving binding futility AND confirming on the full mix."""
    previous = None
    for look in looks[:-1]:
        t = look["information"]
        previous = propagate(previous, t, look["futility_z"] - drift * math.sqrt(t), 12.)
    return crossing(previous, 1., looks[-1]["efficacy_z"] - drift)


@lru_cache(maxsize=32)
def schedule(n):
    require(n >= 256 and n % len(STRATA) == 0, "invalid sequential sample size")
    lengths = layout(n // len(STRATA))
    counts = [len(STRATA) * sum(tier(p) <= i for p, _ in lengths) for i in range(len(TIERS))]
    require(0 < counts[0] < counts[1] < counts[2] < counts[3] == n, "empty length tier")
    looks = [dict(boundary, index=i, tier=name, prompts=count)
             for i, (name, count, boundary) in enumerate(
                 zip(TIERS, counts, efficacy([k / n for k in counts])), 1)]
    lo, hi = FIXED_DRIFT, 6.
    for _ in range(42):
        mid = (lo + hi) / 2
        if confirmation_power(looks, mid) < POWER:
            lo = mid
        else:
            hi = mid
    return dict(method="lan-demets-obf-confirm-v1", looks=looks,
                drift=hi, inflation=(hi / FIXED_DRIFT)**2)


def analyse(look, excess, paired_sd):
    """Use the frozen planning SD even when each stratum has just one observation."""
    se = paired_sd / math.sqrt(look["prompts"])
    z = (EXCESS - excess) / se
    bound = look["efficacy_z"]
    lower = excess - Z95 * se
    upper = None if bound is None else excess + bound * se
    wins = upper is not None and upper <= EXCESS
    if look["futility_z"] is None:
        decision = "confirmed" if wins else "failed"
    elif lower > EXCESS:
        decision = "futility"
    else:
        decision = "efficacy" if wins else "continue"
    return dict(look, excess=excess, se=se, z=z, margin=EXCESS, excess_lb95=lower,
                excess_upper=upper, decision=decision)
