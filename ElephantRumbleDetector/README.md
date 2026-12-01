# Elephant Rumble Detector

Finds forest elephant rumbles in sound recordings and writes Raven selection tables.

**The instructions are in the two PDF tutorials in this folder:**

- `Tutorial - English.pdf`
- `Tutoriel - Francais.pdf` (French)

The window also has links to both (bottom right).

In short: double-click `1 - Install.bat` once per computer, then `2 - Find rumbles.bat` every time. Choose the
recordings, the detector (the proposed approach or the FruitPunch improved model), check the project and deployment
names, and press **Start**.

## Names of the results

Every combined table carries the project, deployment and site in its name, so tables from different deployments
never get mixed up:

| File | What it is |
|---|---|
| `<site folder>\<project>_<deployment>_<site>_all_rumbles.txt` | one Raven table for the whole site |
| `All sites\<project>_<deployment>_all_sites_rumbles.txt` | every site in one table, with a Site column |
| `All sites\<project>_<deployment>_<site>_all_rumbles.txt` | a copy of each site's table, all in one place |
| `<project>_<deployment>_all_rumbles.csv` | every rumble in one list for Excel |

The project and deployment are guessed from the path (`L:\ELP\Projects\<project>\...\<deployment>\<site>\...`)
and can be changed in the window (or `--project` / `--deployment` on the command line).

## For the technical person

- **Two detectors** (`--model proposed|fpi`; the window has a choice, the proposed approach is the default):
  - **Proposed approach** `late_ens+efficientnet_b0_x5` (`model\proposed`, exported from round 2 by
    `tools\detect_best.py export`): AVES on 500 Hz audio and Dasheng-base (`model\dasheng\dasheng_base.pt`, downloaded
    by the installer) on 1 kHz audio, the 5 AVES heads and 5 Dasheng heads averaged, alarm rule on > 0.2, smooth 9,
    at least 6 frames, gap 3, score = max; every alarm re-scored by 5 EfficientNet-B0 checkers (averaged) on a 32 s
    spectrogram, final score = sqrt(first stage x checkers), standard cut-off 0.5 (0.87 before December 2026). Saves `<recording>.events.npy`
    (first frame, last frame, first-stage score, final score of every alarm) so the cut-off can be changed later.
    Checked against the lab run: on `nn03g_20230825_134525.wav` the same 7 alarms as `tools\detect_best.py`,
    scores within 0.0002, probabilities within 0.0006.
  - **FruitPunch improved model:** the improved FruitPunch AI detector `E2_ctx8_noise10_rand3000_gap0.5_hard0_augnone`,
  run 0 (`model\rumble_model.pth`, settings in `model\settings.json`). AVES (`aves-base-bio`)
  embeddings of audio resampled to 500 Hz (scipy `resample_poly`, any input sample rate),
  one per 0.64 s, then a classifier over 17 neighbouring frames (about 11 s). Alarm rule:
  frames over 0.2 after 5-frame smoothing, at least 3 frames, gaps of up to 3 frames joined,
  score = highest frame probability, kept if the score is at least 0.993. This is the same model, rule and
  cut-off that were run on `nn_202306_jun_dep17` and `dz_202512_dec_dep10` with `tools\detect.py`.
  Checks before sharing: on Amogh's recording `nn03g_20230825_134525.wav` the package's
  probabilities match the lab run's to within 0.0014 and the Raven table is identical, and on the
  public Sample A day `nn06a_20191008` it found 140 of the 152 hand-marked rumbles, with 59 of
  its 61 detections real (CPU, 3 min 13 s for the 24 hours on 4 cores).
- **The window** is `rumble_gui.py` (tkinter, part of Python). It runs `rumble_detector.py run`
  in the background, restarts it if it stalls, and shows its output. `rumble_detector.py` with
  no arguments asks the same questions in the console instead.
- **Command line** (inside the folder, with `.venv\Scripts\python.exe`):

  ```
  python rumble_detector.py run "L:\path\deployment" "L:\path\other" --out "D:\results" --cores 8
  python rumble_detector.py run "L:\path\site" --out "D:\results" --device cpu
  python rumble_detector.py run "L:\path\deployment" --out "D:\results" --min-score 0.5
  python rumble_detector.py table --out "D:\results" --min-score 0.95
  python rumble_detector.py setup
  ```

  `--min-score X` on `run` sets the cut-off from the start (the window's Cut-off box does the same); without
  it a new results folder uses the standard cut-off and a resumed one keeps its own. A different cut-off on a
  resumed run also rewrites the tables of the recordings already done.
  `--device auto|gpu|cpu` (default auto), `--cores N`, `--redo` (redo finished recordings),
  `--stall-minutes 20` (exit code 3 when stuck; the double-click launcher restarts it),
  `--prefetch 2` (recordings read ahead while the GPU works). Exit code 4 means the recordings
  folder became unreachable.
- **PyTorch builds the installer picks:** torch 2.4.1 + CUDA 12.1 for most NVIDIA cards,
  torch 2.7.1 + CUDA 12.8 for RTX 50xx (Blackwell), torch 2.4.1 CPU otherwise. If the
  graphics card fails the install test, the installer writes `use_cpu.txt` and the detector
  uses the processor; delete that file to try the card again.
- **No internet on the computer:** copy `aves-base-bio.torchaudio.pt` and
  `aves-base-bio.torchaudio.model_config.json` into `model\aves\` from a computer where the
  install worked. (Python and PyTorch still need to be installed once.)
