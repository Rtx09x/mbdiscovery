"""One-cell Kaggle launcher for the upstream CrystalFold evaluation."""
from contextlib import ExitStack
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from official.register import HERE, UPSTREAM, register

ROOT = Path("/kaggle/working/crystalfold-official")
TMP = Path("/tmp/crystalfold-mbd-official")
SOURCE = TMP/"matbench-discovery"
CACHE = TMP/"data"
MODEL = ROOT/"models/crystalfold/crystalfold"
YAML = SOURCE/"matbench_discovery/models/crystalfold/crystalfold.yml"
ALL = ("discovery","phonons","geometry","diatomics","md")


def atomic_copy(src, dst):
    temp = dst.with_suffix(dst.suffix+".tmp")
    shutil.copy2(src,temp)
    temp.replace(dst)


def setup():
    identity = {"upstream": UPSTREAM, "integration": hashlib.sha256(b"".join(
        p.read_bytes() for p in sorted(HERE.iterdir()) if p.suffix in {".py",".yml"})).hexdigest()}
    manifest = ROOT/"official-run.json"
    if not manifest.exists():
        old = [p for p in Path("/kaggle/input").rglob(manifest.name)
               if json.loads(p.read_text())==identity]
        if len(old)>1:
            raise RuntimeError("Attach only the latest CrystalFold official notebook output.")
        if old:
            # A canceled copy is safe to repeat. Publish the manifest last.
            shutil.copytree(old[0].parent,ROOT,dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(manifest.name,"session.lock"))
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(identity))
        temp.replace(manifest)
    if json.loads(manifest.read_text())!=identity:
        raise ValueError(f"Different benchmark or calculator revision in {ROOT}")
    TMP.mkdir(exist_ok=True)
    if not (SOURCE/".git").exists():
        subprocess.run(["git","init","-q",str(SOURCE)],check=True)
    if subprocess.run(["git","cat-file","-e",UPSTREAM+"^{commit}"],cwd=SOURCE,
                      stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git","fetch","--quiet","--depth=1","https://github.com/janosh/matbench-discovery.git",UPSTREAM],
                       cwd=SOURCE,check=True)
    subprocess.run(["git","checkout","--quiet","--detach",UPSTREAM],cwd=SOURCE,check=True)
    register(SOURCE)
    # Keep the exact registration source with the saved notebook version.
    snapshot=ROOT/"integration"
    snapshot.mkdir(exist_ok=True)
    for src in HERE.iterdir():
        if src.suffix in {".py",".yml"}: atomic_copy(src,snapshot/src.name)
    (snapshot/"registry.patch").write_bytes(subprocess.check_output(["git","diff","--",
        "matbench_discovery/calculators.py","matbench_discovery/phonons"],cwd=SOURCE))
    if (ROOT/"crystalfold.yml").exists():
        atomic_copy(ROOT/"crystalfold.yml",YAML)
    else:
        atomic_copy(YAML, ROOT/"crystalfold.yml")
    CACHE.mkdir(exist_ok=True)
    MODEL.mkdir(parents=True,exist_ok=True)
    if not (CACHE/"models").exists():
        (CACHE/"models").symlink_to(ROOT/"models",target_is_directory=True)
    (ROOT/"logs").mkdir(exist_ok=True)
    if not shutil.which("uv"):
        subprocess.run([sys.executable,"-m","pip","install","-q","uv"],check=True)
        os.environ["PATH"] += os.pathsep+str(Path(sys.executable).parent)+os.pathsep+str(Path.home()/".local/bin")
    os.environ.update(UV_PYTHON="3.14", MBD_CACHE_DIR=str(CACHE),PYTHONUNBUFFERED="1",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    os.environ.pop("MBD_ISOLATED_RUNNER",None)


def gpus():
    cmd=["nvidia-smi","--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"]
    lines=subprocess.check_output(cmd,text=True).splitlines()
    return [tuple(v.strip() for v in row.split(",")) for row in lines]


class Board:
    def __init__(self):
        from IPython.display import HTML,display
        self.html=HTML
        self.handle=display(HTML("<b>CrystalFold · Official Matbench Discovery</b>"),display_id=True)
        self.offsets={}
        self.count=0
        self.errors=0
        self.baseline=None
        self.start=time.monotonic()

    def show(self, label):
        for path in MODEL.glob("wbm-shards/shard-*.jsonl"):
            with path.open("rb") as f:
                offset=self.offsets.get(path,0)
                f.seek(offset)
                for line in f:
                    if not line.endswith(b"\n"): break
                    if b'"record"' in line[:64]:
                        record=json.loads(line)
                        if record.get("type")=="record":
                            self.count+=1
                            self.errors+=bool(record.get("error"))
                    offset+=len(line)
                    self.offsets[path]=offset
        if self.baseline is None:
            self.baseline=self.count
        rate=(self.count-self.baseline)*3600/max(1,time.monotonic()-self.start)
        details=" · ".join(f"{html.escape(name)} #{i}: {u}% · {used}/{total} MiB"
                           for i,name,u,used,total in gpus())
        k=sum(1 for _ in (MODEL/"phonons-shards/records").glob("*.json.gz"))
        score=""
        if (ROOT/"discovery.done").exists():
            import yaml
            metrics=yaml.safe_load((ROOT/"crystalfold.yml").read_text())["metrics"]
            score=f"<br>Official unique-prototype F1 · {metrics['discovery']['unique_prototypes']['F1']:.4f}"
        if (ROOT/"cps.json").exists():
            score+=f"<br>Homepage CPS · {json.loads((ROOT/'cps.json').read_text())['CPS']:.4f}"
        msg=(f"<b>CrystalFold · Official Matbench Discovery</b><p>{html.escape(label)}</p>"
             f"WBM · {self.count:,}/256,963 · {self.errors:,} errors · {rate:,.0f} crystals/h this session"
             f"<br>PhononDB · {k}/103{score}<p>{details}</p>")
        if self.handle: self.handle.update(self.html(msg))


def execute(label, jobs, board, accept_records=False):
    """Each job gets an actual CUDA device and an independent upstream CLI log."""
    with ExitStack() as files:
        children=[]
        try:
            for name,cmd,gpu in jobs:
                log=ROOT/"logs"/(name+".log")
                stream=files.enter_context(log.open("ab"))
                env=dict(os.environ)
                if gpu is not None: env["CUDA_VISIBLE_DEVICES"]=str(gpu)
                proc=subprocess.Popen(cmd,cwd=SOURCE,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                      start_new_session=True)
                children.append((proc,log))
            while True:
                for proc,log in children:
                    code=proc.poll()
                    if code in (0,None): continue
                    with log.open("rb") as f:
                        f.seek(max(0,log.stat().st_size-6000))
                        tail=f.read().decode(errors="replace")
                    # Shared runners return 1 for fully recorded scientific failures.
                    # Only accept their explicit completion message; strict merge checks coverage.
                    last=tail.strip().splitlines()[-1:] or [""]
                    if accept_records and code==1 and last[0].startswith(("Wrote shard ","Completed phonons shard ","Updated kappa metrics")):
                        continue
                    raise RuntimeError(f"{label} failed. {log}\n{tail}")
                if all(p.poll() is not None for p,_ in children): break
                board.show(label)
                time.sleep(6)
        finally:
            for proc,_ in children:
                if proc.poll() is None:
                    try: os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError: pass
            for proc,_ in children:
                try: proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()


def cli(task,*args):
    return ["uv","run","--no-project",f"scripts/run_{task}.py","--model","crystalfold",
            "--device","cuda","--dtype","float32",*map(str,args)]


def evaluation(module,*args):
    return ["uv","run","--no-project","--with-editable",".","python","-m","scripts.evals."+module,
            "--models","crystalfold",*map(str,args)]


def refs(node):
    if isinstance(node,dict):
        if isinstance(node.get("name"),str) and node["name"].startswith("models/"):
            yield node["name"]
        for val in node.values(): yield from refs(val)


def verify(task):
    import yaml
    metrics=yaml.safe_load(YAML.read_text())["metrics"]
    section=metrics[{"geometry":"geo_opt"}.get(task,task)]
    expected={"discovery":("pred_file","run_info_file"),"geometry":("pred_file","rmsd_auc"),
              "phonons":("pred_file","phonon_file","force_file","run_info_file"),
              "diatomics":("pred_file",),"md":("pred_file",)}[task]
    if task=="phonons": section=section["kappa_103"]
    for key in expected:
        if key not in section: raise RuntimeError(f"Missing official {task} result: {key}")
    for name in refs(metrics):
        path=ROOT/name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing official artifact {path}")
    if all(k in metrics for k in ("discovery","geo_opt","phonons")) and "rmsd_auc" in metrics["geo_opt"]:
        f1=metrics["discovery"]["unique_prototypes"]["F1"]
        auc=metrics["geo_opt"]["rmsd_auc"]
        kappa=metrics["phonons"]["kappa_103"]["κ_SRME"]
        (ROOT/"cps.json").write_text(json.dumps(dict(F1=f1,rmsd_auc=auc,kappa_SRME=kappa,
                                                   CPS=.5*f1+.1*auc+.4*(1-kappa/2)),indent=2))


def sharded(task,devices,board):
    # Four fixed WBM shards remain portable when the available GPU count changes.
    count=4 if task=="discovery" else 2
    limit=min(count,len(devices))
    if task=="discovery":
        import psutil
        cores=len(os.sched_getaffinity(0))
        quota=Path("/sys/fs/cgroup/cpu.max")
        if quota.exists():
            amount,period=quota.read_text().split()
            if amount!="max": cores=min(cores,max(1,int(amount)//int(period)))
        available=psutil.virtual_memory().available
        memory=Path("/sys/fs/cgroup/memory.max")
        if memory.exists() and (cap:=memory.read_text().strip())!="max":
            used=int(memory.with_name("memory.current").read_text())
            available=min(available,int(cap)-used)
        if available>=24*2**30 and cores>=4:
            limit=min(count,2*len(devices))
    shard_dir=MODEL/({"discovery":"wbm","phonons":"phonons","diatomics":"diatomics"}[task]+"-shards")
    base=["--n-shards",count,"--shard-dir",shard_dir]
    for start in range(0,count,limit):
        jobs=[(f"{task}-{i}",cli(task,*base,"--shard-index",i,*(["--retry-failures"] if task=="phonons" else [])),devices[i%len(devices)])
              for i in range(start,min(count,start+limit))]
        execute(f"{task} · official shards",jobs,board,accept_records=True)
    execute(f"{task} · merging official artifacts",[(task+"-merge",cli(task,*base,"--merge-shards","--write-yaml"),devices[0])],
            board,accept_records=True)


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"session.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        devices=[d[0] for d in gpus()]
        if not devices: raise RuntimeError("Enable the Kaggle GPU accelerator.")
        setup()
        board=Board()
        # Use the model's declared CUDA wheel and the same editable upstream checkout.
        probe=["uv","run","--no-project","--with-editable",".","--with","torch==2.10.0+cu126",
               "--find-links","https://download.pytorch.org/whl/cu126/torch/","python",str(HERE/"probe.py")]
        os.environ["CF_CAPTURE_FALLBACK"]=str(TMP/"use-eager")
        execute("Checking checkpoint and force predictions on each GPU",
                [(f"probe-{gpu}",probe,gpu) for gpu in devices],board)
        if Path(os.environ["CF_CAPTURE_FALLBACK"]).exists(): os.environ["CF_DISABLE_CAPTURE"]="1"
        phases=os.environ.get("CF_OFFICIAL_TASKS",",".join(ALL)).split(",")
        if set(phases)-set(ALL): raise ValueError(f"Choose tasks from {ALL}")
        for task in phases:
            marker=ROOT/(task+".done")
            if marker.exists():
                verify(task)
                continue
            if task=="geometry":
                if not (ROOT/"discovery.done").exists(): raise ValueError("Geometry needs completed official WBM outputs.")
                execute("Scoring official WBM geometry",[(task,evaluation("geo_opt","--workers",1),None)],board)
            elif task=="md":
                md_dir=MODEL/"md-trajectories"
                listing=["uv","run","--no-project","--with-editable",".","python","-c",
                         "import json; from matbench_discovery.md import default_md_reference_path,list_reference_systems; print(json.dumps(list_reference_systems(default_md_reference_path())))"]
                systems=json.loads(subprocess.check_output(listing,cwd=SOURCE,text=True).splitlines()[-1])
                # One official result file per system, with deterministic group assignments.
                collated=md_dir/"completed"
                collated.mkdir(parents=True,exist_ok=True)
                for start in range(0,len(systems),len(devices)):
                    jobs=[]
                    outputs=[]
                    for device,system in zip(devices,systems[start:start+len(devices)]):
                        saved=collated/f"official-crystalfold-md-metrics-{system}.csv.gz"
                        if saved.exists(): continue
                        folder=md_dir/system
                        jobs.append((f"md-{system}",cli("md","--out-dir",folder,"--systems",system),device))
                        outputs.append((system,folder,saved))
                    execute("Official molecular dynamics",jobs,board)
                    for system,folder,saved in outputs:
                        latest=max(folder.glob(f"*-crystalfold-md-metrics-{system}.csv.gz"),key=lambda p:p.stat().st_mtime)
                        atomic_copy(latest,saved)
                execute("Merging MD systems",[(task+"-merge",evaluation("md","--md-run-dir",collated),None)],board)
            else:
                sharded(task,devices,board)
            verify(task)
            atomic_copy(YAML,ROOT/"crystalfold.yml")
            marker.touch()
        board.show("Selected official tasks complete")


if __name__=="__main__":
    main()
