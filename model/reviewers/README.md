# Independent simulators

Written separately on 18-19 Nov 2026, during the review of the code, without reading `core.c`. They are used only by `compare_S.py`: the silent condition S of our simulator must agree with them.
- `calibration/`: prototype written for the consistency check (C plus Python). `lib.py` loads `core.so`, which is compiled with
  `cc -O2 -shared -fPIC -o calibration/core.so calibration/core.c`.
- `statistics/s_only.c`: simulator of S alone written for the statistics check, with its own landscape generator. It is compiled with
  `cc -O2 -o statistics/s_only statistics/s_only.c -lm`.

`compare_S.py` compiles them itself if they are missing.
