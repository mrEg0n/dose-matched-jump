# Stranger control: readings written before the launch (26 Nov 2026)

## Question

In the block world, partial content from the partner beats silence, the matched jump and full copying.
Does it matter that the content comes from the **partner**, or would part of **any** good solution found on
the same landscape do as well?

## Conditions (T = 50, s = 3, m in {1, 3, 6, 11}; same landscapes, seeds and h* as the note)

- **X(m)**, content of a stranger. The stranger is an independent, silent agent with the same rules as the pair
  (first-improvement climbing, own kick s = 3). It climbs the same landscape on its own stream of random
  numbers and makes one evaluation per turn, so at each exchange it has made as many evaluations as each agent
  of the pair. Its evaluations do not count in the pair's budget. There is one stranger per pair. Its
  trajectory does not depend on m or on the pair, so it is the same in every X and X+ condition.
  - At each exchange, the pair decides who receives exactly as in C(m): the agent with the lower best point
    receives, ties are broken by a coin, and nothing happens if the two best points coincide. The partner's
    height is read for this role; its content never is.
  - The receiver writes the values of the stranger's best point on m random variables.
- **X+(m)**: as X(m), but the copy happens only when the stranger's best point is higher than the receiver's.
  Otherwise the exchange has no effect (dose 0). In C(m) the source is always ahead by construction. X+ removes
  the difference in source quality that X leaves in.
- **VX(m), VX+(m)**: matched jumps that replay the realised doses of X(m) and X+(m), by calendar index, as
  V(m) replays C(m).

## What is by construction

- X and X+ have the same calendar and the same role rule as C. They differ only in the source.
- VX and VX+ have the doses of X and X+ by construction, apart from exchanges skipped because their own pair's
  best points coincide.
- **X gets search effort for free.** A third searcher works on the landscape, and its evaluations are not
  charged to the pair. So X − S and X − C include the value of an extra, uncoupled searcher. In C, by contrast,
  the source is a searcher whose effort the pair already pays for.
- The stranger never receives anything, so its best point stays uncorrelated with the pair. The partner in C
  is correlated with the receiver: their best points coincide at about half of the exchanges.

## Readings, written before seeing any result

At w = 0 (plain NK, K = 10):

- **W0.** X ≈ VX ≈ C ≈ V. Nothing portable, whatever the source.
- If X − VX > 0 at w = 0, content from an unrelated searcher carries something on NK. That would contradict
  the note's reading of NK.

At w = 1 (blocks), main contrasts C − X, X − VX, X − S, and the same with X+:

- **R1. C ≈ X and X > VX.** Content matters, but it need not come from the partner: part of any independent
  good solution serves as well. Then what the pair gains is access to another solution, not anything built by
  the coupling.
- **R2. X > C.** An uncoupled source does better than the partner. This fits the partner being correlated
  with the receiver: a stranger meets the receiver with more blocks it lacks. It would be read together with
  the blocks met per message (expected higher for X than for C) and with the free-effort caveat above.
- **R3. C > X.** Something specific to the partner helps.
  - If C ≈ X+ > X, the specific thing is that the partner is ahead. The source's quality matters, not its
    identity.
  - If C > X+, something beyond quality is at work, such as content that fits the receiver because the two
    share history.
- **R4. X ≈ VX at w = 1.** The stranger's content behaves like a jump. That would mean only a coupled
  partner's content is usable, which runs against what the block world was built to show. It would need
  explaining, not reading as support.

Reported besides the contrasts:
- mean realised dose of C, X, X+, V, VX, VX+;
- fraction of exchanges within the budget at which the stranger is ahead of the receiver;
- blocks met per message: blocks solved in the source and not in the receiver, and how many of them are
  complete right after the message.

The results are reported as they come; any reading of them is matched against the list above.
