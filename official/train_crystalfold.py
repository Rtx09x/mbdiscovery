# CrystalFold | Paste this entire file into one Python cell in an interactive Kaggle notebook.
# Select NVIDIA GPU(s) or TPU v5e-8 and attach rtx09x/crystalfold-mpf-phonons-v1.
# Save notebook outputs between sessions. Attach that version as input to resume.
import os
import sys
import json
import math
import time
import shutil
import hashlib
import zipfile
from collections import deque
import subprocess
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

DATA_HASH = "65a7426e190ada3c94bb84b01f8ee637c53eeed3704ca361fffb6839daa7aece"
RECIPE = "cf-directional-256-v1"
SEED = 411
MAX_EPOCHS = 100
SESSION_HOURS = 8.0
LOCAL_EVERY = 250
KAGGLE = Path("/kaggle/working").is_dir()
WORKSPACE = Path("/workspace") if Path("/workspace").is_dir() else Path.cwd()
INPUT = Path(os.environ.get("CF_DATA_DIR", "/kaggle/input" if KAGGLE else WORKSPACE))
BASE = Path(os.environ.get("CF_OUTPUT_DIR", str((Path("/kaggle/working") if KAGGLE else WORKSPACE) / "crystalfold")))
# This is the original eight-way sample plan, independent of physical worker count.
PLAN_SLOTS = 8
SCRATCH = Path("/tmp/crystalfold-runtime")
CHECKPOINT = BASE / "resume.pt"
STATUS = BASE / "progress.json"
STOP = SCRATCH / "stop"
STATS = SCRATCH / ("train-stats-" + DATA_HASH[:12] + ".npz")


def sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dataset():
    matches = [p.parent for p in INPUT.rglob("manifest.json")
               if sha(p) == DATA_HASH]
    if not matches:
        raise RuntimeError("Attach rtx09x/crystalfold-mpf-phonons-v1 version 1.")
    return matches[0]


def atomic_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def prepare(root):
    """Train-only elemental energy baseline and packing sizes. Never read test labels."""
    import numpy as np
    files = sorted(p for p in root.glob("*.npz") if "-train-" in p.name or "-val-" in p.name)
    gram = np.zeros((119,119))
    rhs = np.zeros(119)
    presence = np.zeros(119)
    sizes = {}
    for p in files:
        with np.load(p) as d:
            ptr = d["z_ptr"]
            sizes[p.stem] = np.stack([np.diff(ptr), np.diff(d["dst_ptr"])], axis=1)
            if p.name.startswith("mpf-train-"):
                z, energies = d["z"], d["energy"].reshape(-1)
                comp = np.stack([np.bincount(z[a:b], minlength=119) for a,b in zip(ptr[:-1],ptr[1:])])
                counts = np.diff(ptr)
                composition = comp / counts[:,None]
                gram += composition.T @ composition
                rhs += composition.T @ (energies / counts)
                presence += comp.sum(0)
    ref = np.linalg.solve(gram + np.eye(119)*1e-8, rhs)
    with np.load(root/"elements.npz") as d:
        props = d["properties"].copy()
        present = d["has_property"].astype(bool)
        for i in range(4):
            valid = present[:,i] & (presence>0)
            mean = np.average(props[valid,i], weights=presence[valid])
            std = np.sqrt(np.average((props[valid,i]-mean)**2, weights=presence[valid]))
            props[:,i] = np.where(present[:,i], (props[:,i]-mean)/max(std,1e-6), 0)
        chem = np.column_stack([d["mat2vec"], props, present, d["has_mat2vec"]]).astype("f4")
    partial=STATS.with_suffix(".partial.npz")
    np.savez(partial, refs=ref.astype("f4"), chem=chem, **sizes)
    partial.replace(STATS)


def worker_imports():
    global np, torch, nn, F, dist
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.distributed as dist


def model_class():
    class Local(nn.Module):
        def __init__(self, d, v, a):
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.edge = nn.Linear(d, a)
            self.radial = nn.Linear(12,a)
            self.angular = nn.Linear(3*a,a)
            self.q = nn.Linear(d,a)
            self.value = nn.Linear(a,a+v)
            self.mix = nn.Sequential(nn.Linear(d+a+2*v,2*d),nn.SiLU(),nn.Linear(2*d,d+v))
            self.rotate_channels = nn.Linear(v,v,bias=False)

        def geometry(self,src,dst,u,basis,cut,acut,num_atoms):
            # Positions are fixed across recurrent passes. Keep this graph attached
            # so forces, stress and their parameter gradients still see every use.
            ux,uy,uz = u.unbind(-1)
            uu = torch.stack((ux*ux,uy*uy,uz*uz,ux*uy,uy*uz,uz*ux),-1)
            query2 = uu*uu.new_tensor([1,1,1,2,2,2])
            count = 1 + acut.new_zeros(num_atoms).index_add(0,src,acut)[src] - acut
            first = (u,u,u.square().sum(-1,keepdim=True))
            second = (uu,query2,(uu*query2).sum(-1,keepdim=True))
            return src,dst,u,self.radial(basis),cut,acut,count[:,None],first,second

        def forward(self, h, vectors, geom):
            src,dst,u,radial,cut,acut,count,first,second = geom
            n = len(h)
            def pool(values):
                return values.new_zeros((n,*values.shape[1:])).index_add(0,src,values)
            x = self.norm(h)
            msg = F.silu(self.edge(x)[dst] + radial)
            # Exact sums over all other angular neighbors for 1, cos(theta), cos(theta)^2.
            # The symmetric second moment needs only six entries for each direction.
            weights = acut[:,None]*msg
            def moment(key, query, self_dot):
                total = pool(weights[:,:,None]*key[:,None,:])[src]
                return ((total*query[:,None,:]).sum(-1)-weights*self_dot)/count
            angular = torch.cat(((pool(weights)[src]-weights)/count,moment(*first),moment(*second)),-1)
            msg = msg + acut[:,None]*self.angular(angular)
            logits = (self.q(x)[src]*msg).sum(-1)/math.sqrt(msg.shape[-1])
            mass = cut*torch.exp(5*torch.tanh(logits/5))
            attention = mass/(1+pool(mass[:,None]).flatten()[src])
            s, direction = self.value(msg).split([msg.shape[-1],vectors.shape[1]],-1)
            scalar = pool(attention[:,None]*s)
            step_v = pool((attention[:,None]*direction)[:,:,None]*u[:,None,:])
            v0 = self.rotate_channels(vectors.transpose(1,2)).transpose(1,2)
            invariant = torch.cat(((v0*step_v).sum(-1),(step_v*step_v).sum(-1)),dim=-1)
            dh,gate = self.mix(torch.cat((x,scalar,invariant),-1)).split([h.shape[-1],vectors.shape[1]],-1)
            return h+dh, vectors+torch.sigmoid(gate)[:,:,None]*step_v

    class CrystalFold(nn.Module):
        def __init__(self, chem, refs):
            super().__init__()
            d,v = 256,16
            self.register_buffer("chem",torch.as_tensor(chem))
            self.register_buffer("refs",torch.as_tensor(refs))
            self.register_buffer("centers",torch.linspace(0,6,12))
            self.z = nn.Embedding(119,48,padding_idx=0)
            self.input = nn.Linear(48+chem.shape[1],d)
            self.local = Local(d,v,24)
            self.ln = nn.LayerNorm(d)
            self.qkv = nn.Linear(d,3*d)
            self.out = nn.Linear(d,d)
            self.ff = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
            self.energy = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,64),nn.SiLU(),nn.Linear(64,1))
            self.v = v

        def global_pass(self,h,mask):
            b,n = mask.shape
            q,k,val = self.qkv(self.ln(h)).view(b,n,3,4,-1).permute(2,0,3,1,4).unbind(0)
            logits = (q @ k.transpose(-1,-2))/math.sqrt(q.shape[-1])
            attn = logits.masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)
            update = (attn @ val).transpose(1,2).reshape(h.shape)
            h = h + self.out(update)
            return h + self.ff(h)

        def forward(self,p,training_derivatives):
            b,n = p["z"].shape
            z = p["z"].flatten()
            mask = p["z"]!=0
            pos = p["pos"].detach().requires_grad_(True)
            strain = torch.zeros_like(p["cell"],requires_grad=True)
            src,dst = p["src"],p["dst"]
            vec = pos[dst]-pos[src]+p["image"]
            strain_e = strain[src//n]
            vec = vec+(vec[:,:,None]*strain_e).sum(1)
            r = (vec.square().sum(-1)+1e-12).sqrt()
            u = vec/r[:,None]
            def cutoff(radius):
                t = (r/radius).clamp(max=1)
                return (1-t)**4*(1+4*t+10*t*t+20*t**3)*p["edge_mask"]
            basis = torch.exp(-2*(r[:,None]-self.centers)**2)
            geom = self.local.geometry(src,dst,u,basis,cutoff(6),cutoff(4),b*n)
            h = self.input(torch.cat((self.z(z),self.chem[z]),-1))
            v = h.new_zeros((len(h),self.v,3))
            atom_energy = self.refs[z]
            estimates = []
            for op in "LGLLGL":
                if op=="G":
                    h = self.global_pass(h,mask)
                else:
                    h,v = self.local(h,v,geom)
                    atom_energy = atom_energy+self.energy(h).flatten()
                    estimates.append((atom_energy.view(b,n)*mask).sum(1))
            dx,de = torch.autograd.grad(estimates[-1].sum(),(pos,strain),
                                        create_graph=training_derivatives)
            stress = (de+de.transpose(-1,-2))*(80.10883104/p["volume"][:,None,None])
            return torch.stack(estimates,1), -dx.view(b,n,3), stress
    return CrystalFold


def bucket(n, quantum):
    return quantum * (1 << (max(1,(n+quantum-1)//quantum)-1).bit_length())


class Records:
    def __init__(self,root):
        self.root = root

    @lru_cache(maxsize=4)
    def shard(self,name):
        folder = os.environ.get("CF_ARRAYS")
        if folder:
            import fcntl
            target = Path(folder)/name
            if not target.is_dir():
                with (Path(folder)/(name+".lock")).open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if not target.is_dir():
                        tmp = target.with_suffix(".partial")
                        tmp.mkdir(exist_ok=True)
                        with zipfile.ZipFile(self.root/(name+".npz")) as archive:
                            for item in archive.infolist():
                                field = Path(item.filename).name
                                if field not in ("material.npy","snapshot.npy"):
                                    with archive.open(item) as src,(tmp/field).open("wb") as out:
                                        shutil.copyfileobj(src,out)
                        tmp.replace(target)
            return {f.stem:np.load(f,mmap_mode="r",allow_pickle=False) for f in target.glob("*.npy")}
        with np.load(self.root/(name+".npz")) as f:
            return {k:f[k] for k in f.files if k not in ("material","snapshot")}

    def record(self,name,i):
        d = self.shard(name)
        return {k:a[d[k+"_ptr"][i]:d[k+"_ptr"][i+1]] for k,a in d.items()
                if not k.endswith("_ptr")}

    def batch(self,item,rank,epoch):
        name, groups = item
        indices = groups[rank]
        valid = len(indices)
        if not valid:
            indices = groups[0][:1]
        rows = [self.record(name,i) for i in indices]
        phonon = name.startswith("phonon")
        targets = {}
        moves = [None]*len(rows)
        if phonon:
            r = rows[0]
            groups3 = r["fc3_group"]
            idx = int(indices[0])
            visit = idx+epoch
            if len(groups3):
                ids = groups3[visit%len(groups3)]
                signs = [1]*4
            elif len(r["pairs"]):
                ids = r["pairs"][visit%len(r["pairs"])]
                signs = [1,1]
            else:
                i = visit%len(r["disp_vec"])
                ids, signs = [i,i],[1,-1]
            moves = [(r["disp_atom"][i], r["disp_vec"][i]*s) for i,s in zip(ids,signs)]
            rows = [r]*len(moves)
            atoms = len(r["z"])
            targets["fc2"] = r["fc2_response"].reshape(-1,atoms,3)[list(ids[::2])].astype("f4")
            targets["dx"] = np.linalg.norm(r["disp_vec"][list(ids[::2])],axis=-1).astype("f4")
            if len(ids)==4:
                f = r["disp_force"].reshape(-1,atoms,3)[ids]
                targets["fc3"] = (-(f[0]+f[1]-f[2]-f[3])/0.0001).astype("f4")
        b = len(rows)
        n = max(len(r["z"]) for r in rows)
        ne = sum(len(r["dst"]) for r in rows)
        if os.environ["CF_BACKEND"] == "tpu":
            b,n,ne = bucket(b,1),bucket(n,8),bucket(ne,128)
        z = np.zeros((b,n),"i8")
        pos = np.zeros((b,n,3),"f4")
        cell = np.tile(np.eye(3),(b,1,1)).astype("f4")
        src,dst = np.zeros((2,ne),"i8")
        image = np.zeros((ne,3),"f4")
        em = np.zeros(ne,"f4")
        energy,force,stress = np.zeros(b,"f4"),np.zeros_like(pos),np.zeros_like(cell)
        start = 0
        for j,(r,move) in enumerate(zip(rows,moves)):
            a = len(r["z"])
            z[j,:a] = r["z"]
            c = r["cell"][0]
            cell[j] = c
            xyz = r["frac"] @ c
            if move is not None: xyz[move[0]] += move[1]
            pos[j,:a] = xyz
            edge = slice(start,start+len(r["dst"]))
            src[edge] = j*n+np.repeat(np.arange(a),r["degree"].astype(int))
            dst[edge] = j*n+r["dst"].astype(int)
            image[edge] = r["shift"] @ c
            em[edge] = 1
            start = edge.stop
            if not phonon:
                energy[j],force[j,:a],stress[j] = r["energy"][0],r["force"],r["stress_GPa"][0]
        arrays = dict(z=z,pos=pos.reshape(-1,3),cell=cell,volume=abs(np.linalg.det(cell)),
                      src=src,dst=dst,image=image,edge_mask=em,energy=energy,force=force,stress=stress,**targets)
        tensors = {k:torch.from_numpy(v) for k,v in arrays.items()}
        if os.environ["CF_BACKEND"] == "cuda":
            tensors = {k:v.pin_memory() for k,v in tensors.items()}
        return tensors,valid


def schedule(sizes,split,epoch):
    rng = np.random.default_rng(SEED+(epoch if split=="train" else 0))
    def steps(kind):
        names = sorted(k for k in sizes if k.startswith(f"{kind}-{split}-"))
        rng.shuffle(names)
        batches=[]
        for name in names:
            shape = sizes[name]
            order = rng.permutation(len(shape))
            # Balance neighboring rank workloads while retaining shuffled bands and shard locality.
            order = order[np.argsort(shape[order,1],kind="stable")]
            chunks=[]
            end=len(order)
            while end:
                largest=order[end-1]
                per=1 if kind=="phonon" else max(1,min(8,256//max(1,shape[largest,0]),12000//max(1,shape[largest,1])))
                start=max(0,end-PLAN_SLOTS*per)
                chunk=order[start:end]
                chunks.append((name,[chunk[r::PLAN_SLOTS].tolist() for r in range(PLAN_SLOTS)]))
                end=start
            rng.shuffle(chunks)
            batches.extend(chunks)
        return batches
    mp=steps("mpf")
    ph=steps("phonon") if split!="train" or epoch>=2 else []
    if split=="val":
        # Fixed panel from several shards, identical for every checkpoint.
        def panel(x,n):
            return [x[i] for i in np.linspace(0,len(x)-1,min(n,len(x)),dtype=int)]
        mp,ph=panel(mp,24),panel(ph,12)
    result=[]
    for i,item in enumerate(mp):
        result.append(item)
        result.extend(ph[i*len(ph)//len(mp):(i+1)*len(ph)//len(mp)])
    return result


def huber(x):
    return F.smooth_l1_loss(x,torch.zeros_like(x),reduction="none",beta=1.)


def mpf_loss(pred,force,stress,energy_ref,force_ref,stress_ref,mask,keep):
    n=mask.sum(1).clamp(min=1)
    ee=(pred-energy_ref[:,None])/n[:,None]
    lf=(huber((force-force_ref)/0.2)*mask[:,:,None]).sum((1,2))/(3*n)
    per_crystal=(huber(ee[:,-1]/0.1)+0.15*huber(ee[:,:3]/0.1).mean(1)+lf
                 +huber((stress-stress_ref)/2.).mean((1,2)))
    return (per_crystal*keep).sum()


def objective(model,p,valid,train,loss_fn=mpf_loss):
    """Loss sums over crystals. The caller divides by the global real-crystal count."""
    pred,force,stress = model(p,train)
    # Store numerator/denominator pairs for five validation MAEs.
    metrics = None if train else pred.new_zeros(10)
    if "fc2" in p:
        atoms=p["fc2"].shape[1]
        f=force[:,:atoms]
        delta=(f[::2]-f[1::2])/(2*p["dx"][:,None,None])
        e2=delta-p["fc2"]
        loss=huber(e2/1.).mean()
        if not train: metrics[6:8]=torch.stack((e2.detach().abs().sum(),pred.new_tensor(e2.numel())))
        if "fc3" in p:
            # Difference pairs first to avoid summing four large nearly equal values.
            e3=-((f[0]-f[2])+(f[1]-f[3]))/0.0001-p["fc3"]
            loss=loss+huber(e3/10.).mean()
            if not train: metrics[8:]=torch.stack((e3.detach().abs().sum(),pred.new_tensor(e3.numel())))
        return loss*valid,None if train else metrics*valid
    mask=(p["z"]!=0)
    keep=torch.arange(len(mask),device=mask.device)<valid
    loss=loss_fn(pred,force,stress,p["energy"],p["force"],p["stress"],mask,keep)
    if train: return loss,None
    ee=(pred-p["energy"][:,None])/mask.sum(1).clamp(min=1)[:,None]
    ef=force-p["force"]
    es=stress-p["stress"]
    live=mask & keep[:,None]
    metrics[:6]=torch.stack(((ee[:,-1].detach().abs()*keep).sum(),keep.sum(),
                             (ef.detach().abs()*live[:,:,None]).sum(),3*live.sum(),
                             (es.detach().abs()*keep[:,None,None]).sum(),9*keep.sum()))
    return loss,metrics


def tree_cpu(value):
    if torch.is_tensor(value): return value.detach().cpu()
    if isinstance(value,dict): return {k:tree_cpu(v) for k,v in value.items()}
    if isinstance(value,list): return [tree_cpu(v) for v in value]
    if isinstance(value,tuple): return tuple(tree_cpu(v) for v in value)
    return value


def tpu_duty(rank,world):
    from libtpu.sdk import tpumonitoring
    metric = tpumonitoring.get_metric("duty_cycle_pct").data
    values = [float(v) for v in (metric() if callable(metric) else metric)]
    value = values[rank] if len(values)==world else values[0]
    if not math.isfinite(value): raise ValueError("Missing TPU utilization")
    return value


def local_batches(item,rank,world,sizes,edge_limit):
    name,groups=item
    slots=[groups[i] for i in range(rank,PLAN_SLOTS,world) if groups[i]]
    if edge_limit and len(slots)>1 and name.startswith("mpf-"):
        indices=[i for slot in slots for i in slot]
        shapes=sizes[name][indices]
        # Bound both the edge tensors and the padded per-crystal attention matrix.
        if shapes[:,1].sum()<=edge_limit and len(indices)*int(shapes[:,0].max())**2<=16*edge_limit:
            yield indices
            return
    for indices in slots:
        yield indices


def train_worker():
    worker_imports()
    from contextlib import nullcontext
    from datetime import timedelta
    cuda = os.environ["CF_BACKEND"] == "cuda"
    if cuda:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        def precision(highest):
            return nullcontext()
    else:
        import torch_tpu
        device = torch.device("tpu")
        def precision(highest):
            level = torch.tpu.Precision.HIGHEST if highest else torch.tpu.Precision.HIGH
            return torch.tpu.precision(level)

    dist.init_process_group("nccl" if cuda else "tpu_dist",timeout=timedelta(minutes=30))
    rank,world=dist.get_rank(),dist.get_world_size()

    torch.manual_seed(SEED)
    torch.set_num_threads(1)  # Independent loader pools share the notebook CPU quota.
    with np.load(STATS) as archive:
        model=model_class()(archive["chem"],archive["refs"])
        sizes={k:archive[k] for k in archive.files if k not in ("chem","refs")}
    signature=(DATA_HASH,RECIPE,PLAN_SLOTS,SEED)
    epoch=cursor=step=0
    best=float("inf")
    best_model=None
    last_val={}
    if CHECKPOINT.exists():
        ck=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
        if ck["signature"]!=signature: raise RuntimeError("Incompatible checkpoint recipe or dataset")
        model.load_state_dict(ck["model"])
        epoch,cursor,step,best=ck["epoch"],ck["cursor"],ck["step"],ck["best"]
        last_val=ck["validation"]
        if rank==0: best_model=ck["best_model"]
    model.to(device)
    # Create the optimizer on the destination device before restoring its moments.
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5,
                          **({"fused":True} if cuda else {"foreach":False}))
    if CHECKPOINT.exists():
        # The weights and Adam moments travel. Kernel flags belong to this device.
        for saved,current in zip(ck["optimizer"]["param_groups"],opt.param_groups):
            for key in ("fused","foreach","capturable"):
                saved[key]=current.get(key)
        opt.load_state_dict(ck["optimizer"])
        del ck
    store=Records(Path(os.environ["CF_INPUT"]))
    loaders = loader_count(world)
    depth = loaders + 1
    pool = ThreadPoolExecutor(max_workers=loaders, initializer=torch.cuda.set_device if cuda else None,
                              initargs=(device,) if cuda else ())
    loader_wait = 0.
    stats_start = time.monotonic()
    edge_limit=min(100000,int(torch.cuda.mem_get_info(device)[0]/2**30)*3500) if cuda else 0
    def stream(plan,start):
        nonlocal loader_wait
        queue = deque()
        seed_epoch = epoch if training else 0
        def jobs():
            for j in range(start,len(plan)):
                for indices in local_batches(plan[j],rank,world,sizes,edge_limit if training else 0):
                    yield j,indices
                yield j,None
        source = jobs()
        def enqueue():
            job = next(source, None)
            if job is not None:
                j,indices = job
                future = None if indices is None else pool.submit(store.batch,(plan[j][0],[indices]),0,seed_epoch)
                queue.append((j,future))
        for _ in range(depth): enqueue()
        while queue:
            j,future = queue.popleft()
            t = time.monotonic()
            batch = future.result() if future is not None else None
            loader_wait += time.monotonic()-t
            enqueue()
            yield j,batch
    def save():
        if rank==0:
            payload=dict(signature=signature,epoch=epoch,cursor=cursor,step=step,
                         model=tree_cpu(model.state_dict()),optimizer=tree_cpu(opt.state_dict()),
                         best=best,best_model=best_model,validation=last_val)
            tmp=CHECKPOINT.with_suffix(".partial")
            torch.save(payload,tmp)
            tmp.replace(CHECKPOINT)
            atomic_json(BASE/"saved.json", {"step":step,"epoch":epoch,"cursor":cursor})
        dist.barrier()
    names=["energy eV/atom","force eV/Å","stress GPa","FC2 eV/Å²","FC3 eV/Å³"]
    def board(phase,total,**more):
        if rank==0:
            atomic_json(STATUS,dict(phase=phase,epoch=epoch+1,step=step,update=cursor,
                                    updates=total,best=best if math.isfinite(best) else None,
                                    validation=last_val,**more))
    # A single flat all-reduce keeps variable graph shapes out of the collective.
    params=list(model.parameters())
    def synchronize_gradients():
        grads=[p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        flat=torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat)
        for p,g in zip(params,flat.split([p.numel() for p in params])):
            p.grad=g.view_as(p)
    # Only the loss needs a conventional first backward. Keep the energy-to-force
    # derivative graph eager. Probe compiled values AND its three incoming gradients.
    loss_fn = mpf_loss
    compile_status = "Eager"
    def select_loss(p):
        nonlocal loss_fn,compile_status
        if not cuda or os.environ.get("CF_COMPILE_LOSS","1")=="0": return
        try:
            candidate=torch.compile(mpf_loss,dynamic=True,fullgraph=True)
            mask=p["z"]!=0
            keep=mask.any(1)
            # Use separate leaves: this probe never touches model/optimizer state.
            pred=(p["energy"][:,None]+0.123).expand(-1,4).clone().requires_grad_()
            force=(p["force"]+0.077).detach().requires_grad_()
            stress=(p["stress"]-0.27).detach().requires_grad_()
            args=(pred,force,stress,p["energy"],p["force"],p["stress"],mask,keep)
            expected=mpf_loss(*args)
            actual=candidate(*args)
            torch.testing.assert_close(actual,expected)
            for a,b in zip(torch.autograd.grad(actual,args[:3]),torch.autograd.grad(expected,args[:3])):
                torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
            loss_fn=candidate
            compile_status="Compiled MPF loss"
        except Exception as exc:
            print(f"MPF loss compiler probe fell back to eager: {exc}",flush=True)
            compile_status="Eager (compiler probe failed)"

    def accumulate(batch,valid,real,phonon):
        inputs={k:v.to(device,non_blocking=True) if cuda else v.to(device) for k,v in batch.items()}
        nonlocal loss_fn,compile_status
        with precision(phonon):
            try:
                loss,_=objective(model,inputs,valid,True,loss_fn)
            except torch._dynamo.exc.TorchDynamoException as exc:
                if loss_fn is mpf_loss or phonon: raise
                print(f"MPF loss compile fallback: {exc}",flush=True)
                loss_fn=mpf_loss
                compile_status="Eager (shape compile failed)"
                loss,_=objective(model,inputs,valid,True)
            (loss/real).backward()
        return loss.detach()

    last_save=time.monotonic()
    def checkpoint_request():
        # Rank zero alone reads wall time. Every rank sees the identical stop decision.
        action=0
        if rank==0:
            if STOP.exists() or time.time()>float(os.environ["CF_STOP_AT"]): action=2
            elif time.monotonic()-last_save>=300: action=1
        flag=torch.tensor([action],
                          device=device,dtype=torch.int32)
        dist.all_reduce(flag)
        return int(flag.item())
    try:
        # Exercise both derivative paths on every accelerator before the first update.
        training=True
        for kind in ("mpf","phonon"):
            key=next(k for k in sorted(sizes) if k.startswith(kind+"-train-"))
            if kind=="phonon":
                sample=int(np.where(np.diff(store.shard(key)["fc3_group_ptr"])>0)[0][0])
            else:
                sample=int(np.argmin(sizes[key][:,1]))
            item=(key,[[sample]]*world)
            p,valid=store.batch(item,rank,0)
            if cuda and kind=="mpf": select_loss({k:v.to(device) for k,v in p.items()})
            with precision(True):
                loss,_=objective(model,{k:v.to(device,non_blocking=True) if cuda else v.to(device) for k,v in p.items()},valid,True)
                loss.backward()
                synchronize_gradients()
                if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params,10,foreach=False)).item():
                    raise RuntimeError(f"Nonfinite {kind} preflight gradient")
            opt.zero_grad(set_to_none=True)
        session_start=time.monotonic()
        session_examples=0
        while epoch<MAX_EPOCHS:
            training=True
            plan=schedule(sizes,"train",epoch)
            model.train()
            board("Training",len(plan))
            report_at=time.monotonic()
            telemetry_at=report_at
            stats_start=report_at
            loader_wait=0.
            segment_start=report_at
            segment_cursor=cursor
            local_count=0
            local_sum=torch.zeros((),device=device)
            opt.zero_grad(set_to_none=True)
            for j,part in stream(plan,cursor):
                phonon=plan[j][0].startswith("phonon")
                real=sum(map(len,plan[j][1]))
                if part is not None:
                    batch,valid=part
                    retry=False
                    try:
                        local_sum+=accumulate(batch,valid,real,phonon)
                    except torch.cuda.OutOfMemoryError:
                        slots=[g for g in plan[j][1][rank::world] if g]
                        if not cuda or len(slots)<2 or valid!=sum(map(len,slots)):
                            raise
                        retry=True
                    if retry:
                        # A fused job is the entire local update. Discard partial gradients
                        # before replaying its original pieces, ahead of any collective.
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        edge_limit=0
                        for indices in slots:
                            small,count=store.batch((plan[j][0],[indices]),0,epoch)
                            local_sum+=accumulate(small,count,real,False)
                    local_count+=valid
                    continue
                progress=epoch+j/len(plan)
                lr=3e-4*min(1,(step+1)/250)*(0.05+0.95*(1+math.cos(math.pi*progress/MAX_EPOCHS))/2)
                for group in opt.param_groups: group["lr"]=lr
                with precision(phonon):
                    synchronize_gradients()
                    norm=nn.utils.clip_grad_norm_(params,5.,foreach=cuda)
                    if not torch.isfinite(norm).item(): raise RuntimeError(f"Nonfinite gradient at step {step}")
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                cursor=j+1
                step+=1
                session_examples+=real
                now=time.monotonic()
                if step==1 or now-telemetry_at>=15:
                    chip={"step":step,"time":time.time(),"input_wait":100*loader_wait/max(1e-6,now-stats_start)}
                    try:
                        free,total=(torch.cuda.mem_get_info(device) if cuda else torch.accelerator.memory.get_memory_info(device))
                        chip.update(free=int(free),total=int(total))
                    except (AttributeError,RuntimeError,TypeError,NotImplementedError):
                        pass
                    try:
                        if cuda:
                            chip["duty"]=float(torch.cuda.utilization(device))
                        else:
                            chip["duty"]=tpu_duty(rank,world)
                    except Exception:
                        pass
                    atomic_json(SCRATCH/f"chip-{rank}.json",chip)
                    telemetry_at=stats_start=now
                    loader_wait=0.
                if rank==0 and (step==1 or time.monotonic()-report_at>10):
                    board("Phonon training" if phonon else "MPF training",len(plan), compiler=compile_status,
                          local_loss=round(local_sum.item()/max(1,local_count),5),
                          lr=round(lr,8),epoch_minutes_left=round((len(plan)-cursor)*(time.monotonic()-segment_start)/(60*max(1,cursor-segment_cursor)),1),
                          crystals_per_sec=round(session_examples/(time.monotonic()-session_start),2))
                    report_at=time.monotonic()
                local_count=0
                local_sum.zero_()
                if step==1 or step%5==0:
                    action=checkpoint_request()
                    if action or step%LOCAL_EVERY==0 or step==1:
                        save()
                        last_save=time.monotonic()
                    if action==2:
                        board("Session saved",len(plan))
                        return
            training=False
            model.eval()
            valplan=schedule(sizes,"val",epoch)
            # Save the boundary as well: an interruption during validation repeats only validation.
            save()
            board("Validation",len(plan))
            metrics=torch.zeros(10,device=device)
            for _,part in stream(valplan,0):
                if part is None: continue
                batch,valid=part
                with precision(True):
                    _,m=objective(model,{k:v.to(device,non_blocking=True) if cuda else v.to(device) for k,v in batch.items()},valid,False)
                    metrics+=m.detach()
            dist.all_reduce(metrics)
            m=metrics.cpu().numpy().reshape(5,2)
            vals=m[:,0]/np.maximum(m[:,1],1)
            last_val={name:round(float(val),6) for name,val,count in zip(names,vals,m[:,1]) if count}
            score=float(np.mean((vals/np.array([0.1,0.2,2,1,10]))[m[:,1]>0]))
            if score<best:
                best=score
                if rank==0: best_model=tree_cpu(model.state_dict())
            epoch+=1
            cursor=0
            save()
            board("Epoch saved",len(plan))
            last_save=time.monotonic()
            if checkpoint_request()==2: return
        board("Training complete",0)
    finally:
        pool.shutdown(wait=True)
        dist.destroy_process_group()


def restore_output():
    import torch
    signature = (DATA_HASH, RECIPE, PLAN_SLOTS, SEED)
    candidates = [CHECKPOINT, *sorted(INPUT.rglob("crystalfold/resume.pt"))]
    if (INPUT/"resume.pt").is_file(): candidates.append(INPUT/"resume.pt")
    latest = None
    for path in candidates:
        if not path.is_file():
            continue
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("signature") != signature:
            raise RuntimeError(f"Incompatible CrystalFold checkpoint: {path}")
        position = (ck["step"], ck["epoch"], ck["cursor"])
        del ck
        if latest is None or position > latest[0]:
            latest = position, path
    if latest and latest[1] != CHECKPOINT:
        tmp = CHECKPOINT.with_suffix(".partial")
        shutil.copyfile(latest[1], tmp)
        tmp.replace(CHECKPOINT)
    return latest[0][0] if latest else None


def cpu_budget():
    available = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return min(available, int(quota)/int(period))
    except (OSError, ValueError):
        pass
    for parent in (Path("/sys/fs/cgroup/cpu"),Path("/sys/fs/cgroup/cpu,cpuacct")):
        try:
            quota = int((parent/"cpu.cfs_quota_us").read_text())
            period = int((parent/"cpu.cfs_period_us").read_text())
            if quota>0 and period>0: return min(available,quota/period)
        except (OSError,ValueError): pass
    return float(available)


def loader_count(workers):
    return max(1,min(4,int(cpu_budget()//workers)))


def controller(source):
    progress=BASE/"session.json"
    atomic_json(progress, {"stage":"Checking notebook outputs"})
    resumed = restore_output()
    root = dataset()
    atomic_json(progress, {"stage":"Preparing training statistics", "restored":resumed})
    if not STATS.exists(): prepare(root)
    # Workers share the extracted arrays when there is enough scratch space.
    # Allow a shared per-session mmap cache only when the full uncompressed set fits.
    expanded = 0
    for pattern in ("*-train-*.npz", "*-val-*.npz"):
        for path in root.glob(pattern):
            with zipfile.ZipFile(path) as archive:
                expanded += sum(item.file_size for item in archive.infolist())
    cache = SCRATCH / ("arrays-" + DATA_HASH[:12])
    use_cache = shutil.disk_usage(SCRATCH).free > expanded * 1.1 + 2**30
    if use_cache: cache.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.update(CF_INPUT=str(root), CF_ARRAYS=str(cache) if use_cache else "",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TORCH_DEVICE_BACKEND_AUTOLOAD="1", PYTHONUNBUFFERED="1")
    import torch
    cuda = torch.cuda.is_available()
    workers = min(PLAN_SLOTS,torch.cuda.device_count()) if cuda else 8
    backend = "cuda" if cuda else "tpu"
    hardware_name = torch.cuda.get_device_name(0) if cuda else "TPU v5e-8"
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS",str(loader_count(workers)))
    env.update(CF_BACKEND=backend, CF_WORKERS=str(workers), TORCH_DEVICE_BACKEND_AUTOLOAD="0" if cuda else "1")
    hardware_info = dict(accelerator=hardware_name, workers=workers, backend=backend,loaders=loader_count(workers))
    log=BASE/"workers.log"
    atomic_json(progress, {"stage":"Starting workers", "restored":resumed, **hardware_info})
    try:
        with log.open("w") as out:
            proc=subprocess.Popen([sys.executable,str(source),"--launch"],stdout=out,stderr=out,env=env)
            try: proc.wait()
            finally:
                if proc.poll() is None:
                    STOP.touch()
                    try: proc.wait(timeout=240)
                    except subprocess.TimeoutExpired: proc.terminate(); proc.wait()
        if proc.returncode:
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size-3500))
                raise RuntimeError(f.read().decode(errors="replace"))
        atomic_json(progress, {"stage":"Session finished", "restored":resumed, **hardware_info})
    finally:
        if cache.is_dir(): shutil.rmtree(cache)


def bootstrap(source):
    import re
    import venv
    smi = shutil.which("nvidia-smi")
    nvidia = smi and subprocess.run([smi,"-L"],capture_output=True).stdout.startswith(b"GPU ")
    if nvidia:
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"]="0"
    try:
        import torch
    except (ImportError,OSError):
        torch = None
    if torch is not None and torch.cuda.is_available():
        os.execv(sys.executable,[sys.executable,str(source),"--control"])
    if nvidia:
        # A notebook can retain a CPU-only PyTorch install after switching from TPU.
        info = subprocess.run([smi],capture_output=True,text=True).stdout
        version = re.search(r"CUDA Version:\s*(\d+)\.(\d+)",info)
        if not version:
            raise RuntimeError("NVIDIA driver found but nvidia-smi could not report CUDA support.")
        driver = tuple(map(int,version.groups()))
        index = "cu128" if driver >= (12,8) else "cu126" if driver >= (12,6) else "cu118"
        envdir = SCRATCH/("torch-"+index)
        py = envdir/"bin/python"
        env = os.environ.copy()
        env.pop("PYTHONPATH",None)
        env["PYTHONNOUSERSITE"]="1"
        ready = envdir/"installed"
        if not ready.exists():
            venv.EnvBuilder(with_pip=True).create(envdir)
            subprocess.run([str(py),"-m","pip","install","numpy"],env=env,check=True)
            subprocess.run([str(py),"-m","pip","install","torch","--index-url",
                            "https://download.pytorch.org/whl/"+index],env=env,check=True)
            subprocess.run([str(py),"-c","import torch; assert torch.cuda.is_available()"],env=env,check=True)
            ready.touch()
        os.execve(str(py),[str(py),str(source),"--control"],env)
    from importlib import metadata
    pins = {"torch": "2.15.0+cpu", "torch_tpu": "0.3.0"}
    try:
        installed = all(metadata.version(name) == version for name, version in pins.items())
    except metadata.PackageNotFoundError:
        installed = False
    if installed:
        probe = subprocess.run([sys.executable, "-c", "import torch, torch_tpu; assert hasattr(torch, 'tpu')"])
        if probe.returncode == 0:
            os.execv(sys.executable,[sys.executable,str(source),"--control"])
    envdir=SCRATCH/"torch-tpu-030"
    py=envdir/"bin/python"
    ready=envdir/"installed"
    if not ready.exists():
        venv.EnvBuilder(with_pip=True).create(envdir)
        def install(*args):
            subprocess.run([str(py),"-m","pip","install","--disable-pip-version-check",*args],check=True)
        install("torch==2.15.0+cpu","--index-url","https://download.pytorch.org/whl/cpu")
        install("torch_tpu==0.3.0","torch==2.15.0+cpu")
        ready.touch()
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    env["PYTHONNOUSERSITE"]="1"
    os.execve(str(py),[str(py),str(source),"--control"],env)


def notebook():
    import html
    from IPython.display import HTML,display
    dataset()
    BASE.mkdir(parents=True,exist_ok=True)
    SCRATCH.mkdir(parents=True,exist_ok=True)
    # A notebook cell has no reliable __file__. Save this exact cell as the worker entry point.
    ip=get_ipython()
    kernel=getattr(ip,"kernel",None)
    current=kernel.get_parent().get("content",{}).get("code","") if kernel else ""
    history=[*ip.history_manager.input_hist_raw,current]
    code=next((s for s in reversed(history) if "def train_worker():" in s and
               "def notebook():" in s and "if __name__" in s),None)
    if not code: raise RuntimeError("Paste the complete trainer into one Python cell.")
    source=SCRATCH/"trainer.py"
    import fcntl
    lock=(SCRATCH/"writer.lock").open("w")
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError("The trainer already has an active notebook cell.")
    source.write_text(code)
    for f in [STOP,STATUS,BASE/"session.json",*SCRATCH.glob("chip-*.json")]: f.unlink(missing_ok=True)
    environ=os.environ.copy()
    environ.update(CF_STOP_AT=str(time.time()+3600*SESSION_HOURS),PYTHONUNBUFFERED="1")
    live=display(HTML("<b>CrystalFold</b> · Detecting accelerator"),display_id=True)
    try:
        import psutil
        host=psutil.Process()
        psutil.cpu_percent()
    except ImportError:
        psutil=None
    previous_cpu=None
    def hardware(ctl):
        nonlocal previous_cpu
        budget=cpu_budget()
        values={"Available CPUs":f"{budget:g}","Disk free":f"{shutil.disk_usage(BASE).free/2**30:.1f} GiB"}
        if psutil:
            mem=psutil.virtual_memory()
            avail,total=mem.available,mem.total
            try:
                limit=int(Path("/sys/fs/cgroup/memory.max").read_text())
                used=int(Path("/sys/fs/cgroup/memory.current").read_text())
                avail,total=min(avail,max(0,limit-used)),min(total,limit)
            except (ValueError,OSError): pass
            values["Available RAM"]=f"{avail/2**30:.1f} / {total/2**30:.1f} GiB"
            cpu=0.
            for proc in [host,*host.children(recursive=True)]:
                try:
                    ts=proc.cpu_times()
                    cpu+=ts.user+ts.system
                except psutil.Error: pass
            now=time.monotonic()
            if previous_cpu:
                elapsed=now-previous_cpu[0]
                values["Notebook CPU / quota"]=f"{min(100,max(0,100*(cpu-previous_cpu[1])/max(.001,elapsed*budget))):.0f}%"
            previous_cpu=(now,cpu)
        chips=[json.loads(f.read_text()) for f in SCRATCH.glob("chip-*.json")]
        chips=[c for c in chips if time.time()-c["time"]<60]
        values["Loader threads per worker"]=ctl.get("loaders","—")
        values["Workers reporting"]=f"{len(chips)} / {ctl.get('workers','—')}"
        if chips:
            values["Slowest input queue · wait"]=f"{max(c['input_wait'] for c in chips):.1f}%"
        duty=[c["duty"] for c in chips if "duty" in c]
        values["Accelerator use · mean / lowest"]=(f"{sum(duty)/len(duty):.0f}% / {min(duty):.0f}%"
                                             if duty else "Awaiting driver data")
        hbm=[c for c in chips if c.get("total",0)>0]
        if hbm:
            values["Least free chip memory"]=f"{min(c['free'] for c in hbm)/2**30:.1f} GiB"
        return values
    def paint():
        def read(path):
            return json.loads(path.read_text()) if path.exists() else {}
        ctl=read(BASE/"session.json")
        data=read(STATUS)
        values={"Runtime":("Running" if data and ctl.get("stage")=="Starting workers" else ctl.get("stage","Installing dependencies")),"Phase":data.get("phase","Setup"),
                "Epoch":data.get("epoch","—"),"Optimizer step":data.get("step",0),
                "Epoch updates":f"{data.get('update',0)} / {data.get('updates','—')}",
                "Loss execution":data.get("compiler","—"),"Epoch ETA (min)":data.get("epoch_minutes_left","—"),"Last loss · chip 0":data.get("local_loss","—"),"Crystals/s · session":data.get("crystals_per_sec","—"),
                "Best validation score ↓":data.get("best") if data.get("best") is not None else "—",
                "Checkpoint in Output":read(BASE/"saved.json").get("step",ctl.get("restored","—")),
                **hardware(ctl),
                **{f"Validation · {k}":v for k,v in data.get("validation",{}).items()}}
        cards="".join("<div style='padding:8px 14px'><small>"+html.escape(str(k))+
                      "</small><br><b>"+html.escape(str(v))+"</b></div>" for k,v in values.items())
        live.update(HTML("<div style='font:14px system-ui;color:#eaf4ef;background:#162720;border-radius:10px;padding:16px'>"
                         "<strong>CrystalFold</strong> · "+html.escape(ctl.get("accelerator","Detecting hardware"))+"<div style='display:flex;flex-wrap:wrap'>"+cards+
                         "</div>"+html.escape(ctl.get("message",""))+"</div>"))
    with (BASE/"setup.log").open("w") as log:
        proc=subprocess.Popen([sys.executable,str(source),"--bootstrap"],stdout=log,stderr=log,env=environ,start_new_session=True)
        try:
            while proc.poll() is None:
                paint()
                time.sleep(5)
        except KeyboardInterrupt:
            STOP.touch()
            live.update(HTML("<b>CrystalFold</b> · Saving at the next update boundary"))
            proc.wait()
        finally:
            paint()
            lock.close()
    if proc.returncode:
        with (BASE/"setup.log").open("rb") as f:
            f.seek(max(0,f.seek(0,2)-3500))
            raise RuntimeError(f.read().decode(errors="replace"))


if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else ""
    if mode=="--bootstrap": bootstrap(Path(__file__).resolve())
    elif mode=="--control": controller(Path(__file__).resolve())
    elif mode=="--launch":
        import torch
        from torch.distributed.run import main as torchrun
        if os.environ["CF_BACKEND"]=="tpu":
            import torch_tpu
            torch.tpu.distributed.set_tpu_launch_env()
        torchrun(["--standalone","--nproc-per-node="+os.environ["CF_WORKERS"],str(Path(__file__).resolve()),"--worker"])
    elif mode=="--worker": train_worker()
    else: notebook()
