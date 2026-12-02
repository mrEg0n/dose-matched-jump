#!/bin/sh
# Regenerates every number and figure of the note from scratch (under a minute on a 12-core laptop).
# Needs a C compiler (cc), Python 3 with numpy and matplotlib. Run from the repository root.
#   ./reproduce.sh          the standard run below
#   ./reproduce.sh --map    the ten further plain-NK settings only (about 8 minutes; ~310 MB of raw output in
#                           model/results/nk_map/, not tracked by git; tables, the two map claims of the note and
#                           the launch manifest in model/results/map_analysis/)
#   ./reproduce.sh --additive  the additive family only (model/results/portable/additive/)
#   ./reproduce.sh --kick-size robustness of the kick size, s = 1 to 5 (under a minute; tables in
#                           model/results/kick_size/, raw per-landscape files not tracked by git)
set -e
cd model
if [ "$1" = "--map" ]; then
    if [ -e results/nk_map/manifest.json ]; then
        echo "model/results/nk_map/ already holds a launch: remove that folder to run the map again." >&2
        exit 1
    fi
    python3 nk_map.py --procs 12                                                  # NK map, one launch, fixed seeds
    python3 map_analysis.py                                                     # tables
    python3 claims_map.py                                                        # the two map claims of the note
    cp results/nk_map/manifest.json results/map_analysis/manifest_nk_map.json # fingerprints of core.c, nk.py, nk_map.py
    exit 0
fi
if [ "$1" = "--kick-size" ]; then
    python3 kick_size.py                                                         # block family at s = 1..5, w = 0, 0.7, 1
    exit 0
fi
if [ "$1" = "--additive" ]; then
    python3 portable.py                                                     # additive family, N = 22, 60 landscapes per w
    python3 portable.py --structure                                         # its peak structure and S alone, 10 landscapes per w
    exit 0
fi
python3 test_core.py                                                            # 19 tests of the simulator
FAMILY=block REPLICA=1 python3 portable.py --nl 200 --w 0,0.5,0.7,0.9,1   # block family, Fig. 1a-b
KICK=0 FAMILY=block python3 portable.py --w 0,1                      # no own kick, Fig. 3
python3 mechanism.py                                                            # block counts, Fig. 1c
python3 fragments.py                                                             # fragments of solved blocks, C(6) and V(6)
python3 time_intervals.py                                                      # time to h*
python3 note/note_figures.py                                                      # Fig. 1 and 3 + figure_numbers.txt
python3 note/text_numbers.py                                                     # other numbers in the text
python3 stranger.py                                                              # stranger control X, X+, VX, VX+
python3 note/stranger_figure.py                                                  # its figure, Fig. 2
# Longer runs, not needed for the main figures:
#   FAMILY=block python3 portable.py --w 0,0.5,0.7,0.9,1                         # first launch of the block family, 60 landscapes (block_b5/)
#   FAMILY=block python3 portable.py --structure                       # peak structure per w (51% at w = 0)
#   ./reproduce.sh --additive                                                     # additive family (N = 22, see above)
#   ./reproduce.sh --map                                                          # ten further plain-NK settings (see above)
#   python3 compare_S.py                                                        # silent condition vs two independent simulators
