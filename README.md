# CrystalFold on Matbench Discovery

Select **GPU T4 ×2** in a Kaggle notebook, turn Internet on, and run this cell.

```python
from urllib.request import urlretrieve
urlretrieve("https://raw.githubusercontent.com/Rtx09x/mbdiscovery/main/crystalfold_wbm.py", "/tmp/crystalfold_wbm.py")
%run /tmp/crystalfold_wbm.py
```

The evaluator downloads the SHA-256-verified checkpoint from this repository. It uses the validation-best weights in a training backup saved after 18 completed epochs, at optimizer step 113475 in epoch 19. The saved best validation score was 0.406464. The published file contains inference weights. Keep the original Kaggle backup to resume training.

Matbench Discovery 1.4.0 runs the WBM discovery shards using its default FIRE optimizer and FrechetCellFilter. Up to 500 steps are allowed at 0.05 eV/Å. Each GPU handles batched CrystalFold energy, force, and stress requests from independent relaxations. The official scorer compares predictions with WBM ground truth. The live comparison uses M3GNet predictions on the same completed IDs, labeled by version. CrystalFold evaluation can proceed without the comparison file.

Results are saved in `/kaggle/working/crystalfold-wbm`. Save the notebook output and attach it to another evaluation session to resume. Full coverage exports formation-energy predictions and relaxed structures. This runner evaluates the discovery task. The combined leaderboard score also needs other tasks.

## Official Kaggle evaluation

Use a fresh notebook with Internet enabled and GPU T4 ×2. Clone this repository,
then run `%run /tmp/mbdiscovery/kaggle_official.py` from that checkout. The
official entry point uses a pinned Matbench Discovery checkout and registers
the calculator and phonon adapter. WBM, phonons, geometry, diatomics and MD
run in that order. To run only the homepage tasks, set
`os.environ["CF_OFFICIAL_TASKS"] = "discovery,phonons,geometry"` before launch.
Diatomics and MD can run later against the same output.

Save the complete `/kaggle/working/crystalfold-official` directory as notebook
output before leaving the session. Attach the latest official output to a new
notebook and run the same revision to resume. The earlier custom evaluator's
SQLite database belongs to a different protocol. Task logs, runner shards,
canonical prediction files, run provenance, harmonic phonon data, force sets,
updated model YAML and the computed homepage CPS are kept in the official
output. Final public artifact links, the author's contact, license choices
and training-overlap disclosure are submission metadata to fill
before opening the upstream PR.
