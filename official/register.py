"""Install the CrystalFold integration into a pinned Matbench Discovery checkout."""
from pathlib import Path
import shutil

UPSTREAM = "2ec7b713e9b3a9ecb65def69860864f6929e54ff"
HERE = Path(__file__).resolve().parent


def insert(path, before, after):
    text = path.read_text()
    if after in text:
        return
    if text.count(before) != 1:
        raise ValueError(f"Unsupported registry layout in {path}")
    path.write_text(text.replace(before, after))


def register(root):
    package = root/"matbench_discovery"
    dest = package/"models/crystalfold"
    dest.mkdir(exist_ok=True)
    for name in ("calculator.py","network.py","phonons.py","train_crystalfold.py"):
        shutil.copy2(HERE/name, dest/name)
    if not (dest/"crystalfold.yml").exists():
        shutil.copy2(HERE/"crystalfold.yml",dest/"crystalfold.yml")
    insert(package/"calculators.py", "CALCULATORS: _CalcRegistry =",
           'def _crystalfold(device, dtype="float32", checkpoint=None):\n'
           '    from matbench_discovery.models.crystalfold.calculator import make_calculator\n'
           '    return make_calculator(device, dtype, checkpoint)\n\n\nCALCULATORS: _CalcRegistry =')
    insert(package/"calculators.py", '        "mace_soyo_mptrj":',
           '        "crystalfold": _checkpoint_spec(_crystalfold, ext=".pt"),\n        "mace_soyo_mptrj":')
    insert(package/"phonons/adapters/__init__.py", '    if model == "pet_oam_xl_1_0_0":',
           '    if model == "crystalfold":\n'
           '        from matbench_discovery.models.crystalfold.phonons import CrystalFoldPhononAdapter\n'
           '        return CrystalFoldPhononAdapter()\n    if model == "pet_oam_xl_1_0_0":')
    insert(package/"phonons/pipeline.py", 'if adapter_name != "equflash":',
           'if adapter_name not in {"equflash", "crystalfold"}:')
