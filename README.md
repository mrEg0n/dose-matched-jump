# A dose-matched jump separates content from perturbation in partial copying

Andrea Pedroni, methods note, December 2026. **[Read the note (PDF)](Pedroni_2026_dose-matched_jump.pdf)**

DOI: [10.5281/zenodo.24751127](https://doi.org/10.5281/zenodo.24751127)

## Abstract

Communication between two individuals is always lossy, and the loss is usually counted as a cost. Nonetheless, models of collective search suggest that this loss can make cooperation more effective. In those models, sharing part of a solution often beats sharing all of it, and the usual explanation is transient diversity. A message that carries only part of a solution, however, not only brings information from the sender but also moves the receiver away from where it stood. How much of the advantage of partial sharing comes from the content of the message and how much from the move remains unclear. In this methods note, we separate the two in a minimal model of two hill-climbing agents, pairing every partial copy with a random jump of the same size. On a plain NK landscape with high epistasis, where a piece of a solution rarely keeps its value elsewhere, the sender's content adds nothing to the jump. On a landscape of separable blocks, by contrast, it beats both the jump and full copying. The advantage of partial copying returns, even on plain NK, once the agents can no longer escape a peak on their own, and there a random jump of the same size yields the same advantage. This dose-matched jump is thus a cheap control for models of this kind. More broadly, our results suggest that a lossy exchange may help not only through what it carries, but also by shaking the receiver off familiar ground when it cannot escape a peak on its own.

## Repository contents

This repository contains everything needed to reproduce the note: the simulator, the analyses and their outputs, the
scripts that draw the figures and compute every number cited in the text, and the LaTeX source. Seeds are fixed, so
rerunning the code regenerates the exact same numbers and figures as in the note.

## Reproduce

Requirements: a C compiler (`cc`), Python 3 with `numpy` and `matplotlib` (`pip install -r requirements.txt`).

| Command | What it regenerates | Time (12-core laptop) |
| --- | --- | --- |
| `./reproduce.sh` | the standard run (below) | under a minute |
| `./reproduce.sh --map` | the ten further plain-NK settings: tables and the two map claims in `model/results/map_analysis/` (raw output, ~310 MB, not stored) | about 8 minutes |
| `./reproduce.sh --additive` | the additive family, in `model/results/portable/additive/` | about half a minute |
| `./reproduce.sh --kick-size` | the kick-size check, s = 1 to 5, in `model/results/kick_size/` | under half a minute |

The standard run executes the 19 tests of the simulator and regenerates the
block-family results, the stranger control, the fragments of solved blocks, the figures (`model/note/fig1`, `fig2`,
`fig3`) and every number in the text
(`model/note/figure_numbers.txt`, `model/note/text_numbers.txt`). Seeds are fixed, so the output files are
identical to the ones in this repository, apart from the lines that report running times and the creation dates
inside the figure PDFs. Other runs (the peak structure of the block family, the check of the silent condition
against two independent simulators) are listed at the end of `reproduce.sh`; their outputs are included.

The note itself is `model/note/note.tex` (compile with `latexmk -pdf`).

## Layout

| Path | What it is |
| --- | --- |
| `Pedroni_2026_dose-matched_jump.pdf` | the note |
| `model/core.c` | the simulator (compiled automatically by `nk.py`) |
| `model/nk.py` | landscapes, condition names, `run()` |
| `model/portable.py` | landscape families (block / additive), calibration of h*, conditions against silence |
| `model/mechanism.py` | solved blocks per agent and per message (Fig. 1c) |
| `model/fragments.py` | fragments of solved blocks under C(6) and V(6), read from the simulator's trace |
| `model/time_intervals.py` | time to h* with paired intervals |
| `model/stranger.py` | stranger control: content of an independent searcher, X(m), X+(m), and their matched jumps (readings written before the launch: `model/note/READINGS_stranger.md`) |
| `model/test_core.py` | automated tests (uses `sim.py`, an earlier independent implementation) |
| `model/compare_S.py`, `model/reviewers/` | silent condition against two independent simulators |
| `model/nk_map.py`, `model/map_analysis.py`, `model/claims_map.py` | the ten further plain-NK settings and the two map claims of the note (`./reproduce.sh --map`) |
| `model/note/` | LaTeX source, figure scripts, numbers cited in the text |
| `docs/validated_text.md` | the validated text of the note, from which the LaTeX source was set |
| `model/results/` | all outputs used by the note |

Environment variables: `FAMILY` (`block` or `additive`), `KICK` (own kick s), `REPLICA`. The conditions keep the
names used in the note: `S`, `C(m)`, `V(m)`, `TP`.

## License

MIT (see `LICENSE`).
