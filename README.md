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
