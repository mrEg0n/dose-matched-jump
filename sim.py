"""Core simulation: two hill-climbing agents on a shared NK landscape,
coupled by a lossy symbolic channel.

The design separates *meaning* from *message*: when agents exchange,
the claim "my solution is better than yours" is transmitted perfectly
(it drives the adoption decision), but the solution itself — the content —
crosses a channel that flips each bit with probability eps. At eps = 0
communication is perfect and the receiver becomes an exact copy of the
sender. At eps > 0 the receiver adopts a slightly *misunderstood* version
of the sender's solution.
"""

import numpy as np


def make_landscape(n, k, rng):
    """Fully enumerate an NK fitness landscape.

    Returns F, an array of length 2**n with F[g] the fitness of genome g
    (genomes are integers whose bits are the loci), normalized so that
    min = 0 and max = 1 exactly.
    """
    tables = rng.random((n, 2 ** (k + 1)))
    states = np.arange(2 ** n, dtype=np.int64)
    F = np.zeros(2 ** n, dtype=np.float64)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        positions = np.concatenate(([i], rng.choice(others, size=k, replace=False)))
        sub = np.zeros(2 ** n, dtype=np.int64)
        for j, p in enumerate(positions):
            sub |= ((states >> p) & 1) << j
        F += tables[i, sub]
    F -= F.min()
    F /= F.max()
    return F


def is_local_optimum(F, g, n):
    return all(F[g ^ (1 << b)] <= F[g] for b in range(n))


def transmit(sender, receiver, n, m, eps, rng):
    """Compose what the receiver hears.

    The sender can only express m of its n loci (the channel's bandwidth:
    language is a low-dimensional projection of the internal state). Each
    expressed bit flips with probability eps (fidelity). The remaining
    loci keep the receiver's own values — its private, unshareable part.
    """
    if m >= n and eps == 0.0:
        return sender
    g = receiver
    expressed = rng.choice(n, size=m, replace=False)
    flips = rng.random(m) < eps if eps > 0.0 else np.zeros(m, dtype=bool)
    for j, b in enumerate(expressed):
        b = int(b)
        bit = ((sender >> b) & 1) ^ int(flips[j])
        g = (g & ~(1 << b)) | (bit << b)
    return g


def recombine(sender, receiver, n, rng, m=None, p=0.5):
    """*Collaboration* by uniform crossover over m expressed loci.

    The sender expresses m of its n loci (the same bandwidth knob as copy);
    but instead of overwriting them, each expressed locus independently keeps
    the receiver's bit or takes the sender's with probability p. The
    child is a recombination, so the receiver stays itself rather than
    becoming a copy. This is the "collaborate" primitive (Akcakir et al.
    2025) versus "copy": SAME bandwidth m, the only difference is overwrite
    vs recombine. m=None (or m>=n) expresses every locus.

    p is the per-locus adoption probability (default 0.5, standard uniform
    crossover). With m=n and p swept, this becomes the *blend* knob: a
    full-bandwidth channel whose mixing rate r=p is set by adoption
    probability rather than by bandwidth -- an independent third knob onto
    the same coupling rate (the receiver adopts each differing locus toward
    the sender w.p. p, so r = p exactly), used to test that the optimal
    mixing rate is not an artifact of the bandwidth axis.
    """
    if m is None or m >= n:
        loci = np.arange(n)
    else:
        loci = rng.choice(n, size=m, replace=False)
    take = rng.random(len(loci)) < p  # take the sender's bit here, w.p. p
    g = receiver
    for j, b in enumerate(loci):
        if take[j]:
            b = int(b)
            bit = (sender >> b) & 1
            g = (g & ~(1 << b)) | (bit << b)
    return g


def collaborate_positional(F, sender, receiver, n, masks, m=None, rng=None):
    """Positional collaboration (Akcakir-style), as opposed to recombination.

    The receiver stays anchored to its OWN state and climbs; the sender's
    expressed loci only *enlarge its move set* with paired (2-bit) steps
    toward the sender, among the loci where the two differ. The receiver is
    never set to a fused or copied state: its new state is whatever its own
    steepest ascent reaches over this enriched neighborhood, so identity is
    preserved by construction. A wholesale jump onto the sender is possible
    only when the two differ in <=2 expressed loci, i.e. near full bandwidth
    and already nearly identical. m = expressed (visible) loci; None => all.

    Returns (state, cost) like interpret().
    """
    diff = [b for b in range(n) if ((sender >> b) & 1) != ((receiver >> b) & 1)]
    if m is not None and m < n and len(diff) > m:
        diff = [int(b) for b in rng.choice(diff, size=m, replace=False)]
    diff = set(int(b) for b in diff)
    g, fg = int(receiver), float(F[receiver])
    cost = 0
    while True:
        best, bestf = g, fg
        cost += n
        nbrs = g ^ masks
        fn = F[nbrs]
        j = int(np.argmax(fn))
        if fn[j] > bestf:
            best, bestf = int(nbrs[j]), float(fn[j])
        cur = [b for b in diff if ((sender >> b) & 1) != ((g >> b) & 1)]
        for ii in range(len(cur)):
            for jj in range(ii + 1, len(cur)):
                cand = g ^ (1 << cur[ii]) ^ (1 << cur[jj])
                cost += 1
                fc = F[cand]
                if fc > bestf:
                    best, bestf = int(cand), float(fc)
        if bestf > fg:
            g, fg = best, bestf
        else:
            return g, cost


def hamming(a, b):
    return bin(a ^ b).count("1")


def interpret(F, g, n, masks, steps=None, mode="steep", rng=None):
    """The receiver's act of understanding: carry the message toward a more
    coherent version of it before judging it.

    steps: maximum improving moves. None = run to a local optimum (the
        default, a strong deterministic local search); 0 = no interpretation
        at all (adopt the raw merged message); a small int = bounded ascent.
    mode: "steep" inspects all n neighbors and takes the best improving one
        (cost n per step); "noisy" probes one random neighbor at a time and
        takes it if better (cost 1 per probe, weaker and stochastic).

    Returns (interpretation, cognitive_cost), the cost charged to the clock.
    The robustness experiment varies steps/mode to check that the headline
    findings are not artifacts of a powerful interpreter.
    """
    if steps == 0:
        return g, 0
    cost = 0
    fg = F[g]
    it = 0
    while steps is None or it < steps:
        it += 1
        if mode == "steep":
            cost += n
            nbrs = g ^ masks
            fn = F[nbrs]
            j = int(np.argmax(fn))
            if fn[j] > fg:
                g, fg = int(nbrs[j]), float(fn[j])
            else:
                break
        else:  # "noisy": single random improving step (first-improvement)
            cost += 1
            cand = g ^ (1 << int(rng.integers(n)))
            fc = F[cand]
            if fc > fg:
                g, fg = int(cand), float(fc)
    return g, cost


def run_pair(F, n, eps, rng, *, bandwidth=None, kick=None, mode="copy",
             interpret_steps=None, interpret_mode="steep", mix_p=0.5,
             communicate=True, exchange_every=10, max_steps=200_000,
             record_every=0, adopt="evaluate", target=1.0):
    """One run: two agents, stochastic hill climbing + periodic dialogue.

    Each dialogue: the better agent (by lossless claim) expresses
    `bandwidth` of its n loci through the channel (with per-bit error eps);
    the receiver merges them into its private state, interprets the result
    (steepest-ascent to a local optimum, charged in time) and then either
    adopts it unconditionally (adopt="trust") or only if the interpretation
    improves on what it already has (adopt="evaluate").

    kick: ablation control. Instead of receiving the partner's content,
    the worse agent flips `kick` random bits of its OWN state on the same
    schedule, with the same interpretation cost and adoption rule. Same
    perturbation size, zero information from the partner.

    mode: "copy" (default) forms the message by overwriting `bandwidth` of
    the receiver's loci with the sender's (the lossy channel above);
    "collaborate" forms it by full-bandwidth uniform crossover (see
    `recombine`) so the receiver recombines rather than becomes the sender.
    The contrast isolates state-overwriting from bandwidth.

    Returns a dict with:
      hit   - system clock at which an agent reached the target (None if never)
      dead  - clock at which the system became provably frozen (None if not)
      best  - best fitness reached
      traj  - list of (t, hamming(a,b), best_fitness) if record_every > 0
    """
    size = 1 << n
    if bandwidth is None:
        bandwidth = n
    masks = 1 << np.arange(n, dtype=np.int64)
    a = int(rng.integers(size))
    b = int(rng.integers(size))
    fa, fb = F[a], F[b]
    hit = dead = None
    traj = [] if record_every else None
    CHUNK = 8192
    pos = CHUNK
    t = 0
    next_exchange = exchange_every
    next_record = record_every
    while t < max_steps:
        t += 1
        if pos >= CHUNK:
            bits_a = rng.integers(0, n, size=CHUNK)
            bits_b = rng.integers(0, n, size=CHUNK)
            pos = 0
        na = a ^ (1 << int(bits_a[pos]))
        nb = b ^ (1 << int(bits_b[pos]))
        pos += 1
        if F[na] > fa:
            a, fa = na, F[na]
        if F[nb] > fb:
            b, fb = nb, F[nb]

        if t >= next_exchange:
            if communicate:
                # The *claim* (who is better) travels losslessly; the
                # *content* travels through the lossy channel; the receiver
                # pays in time to interpret what it heard.
                if fa != fb:
                    sender, receiver = (a, b) if fa > fb else (b, a)
                    if mode == "positional":
                        interp, cost = collaborate_positional(
                            F, sender, receiver, n, masks, m=bandwidth, rng=rng)
                    else:
                        if kick:
                            msg = receiver
                            for bit in rng.choice(n, size=kick, replace=False):
                                msg ^= 1 << int(bit)
                        elif mode == "collaborate":
                            msg = recombine(sender, receiver, n, rng, m=bandwidth, p=mix_p)
                        else:
                            msg = transmit(sender, receiver, n, bandwidth, eps, rng)
                        interp, cost = interpret(F, msg, n, masks,
                                                 steps=interpret_steps,
                                                 mode=interpret_mode, rng=rng)
                    t += cost
                    if adopt == "trust" or F[interp] > F[receiver]:
                        if fa > fb:
                            b, fb = interp, F[interp]
                        else:
                            a, fa = interp, F[interp]
                # Two identical agents on a local optimum are dead at ANY
                # eps: adoption requires strictly better fitness, so equal
                # twins never exchange again, and climbing cannot move.
                if a == b and is_local_optimum(F, a, n):
                    dead = t
                    break
            else:
                # No communication: dead as soon as both are stuck.
                if is_local_optimum(F, a, n) and is_local_optimum(F, b, n):
                    dead = t
                    break
            next_exchange = t + exchange_every

        if record_every and t >= next_record:
            traj.append((t, hamming(a, b), max(fa, fb)))
            next_record = t + record_every

        if fa >= target or fb >= target:
            hit = t
            break

    if record_every and dead is not None:
        traj.append((dead, hamming(a, b), max(fa, fb)))
    return {"hit": hit, "dead": dead, "best": max(fa, fb),
            "hamming": hamming(a, b), "a": int(a), "b": int(b), "traj": traj}
