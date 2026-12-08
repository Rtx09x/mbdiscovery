# CrystalFold WBM discovery evaluation. Paste the entire file into a Kaggle Python cell.
# Select GPU T4 x2 and enable Internet. The validation-best weights download from GitHub.
# Attach an earlier WBM notebook output to continue an interrupted evaluation.
import csv
import gzip
import hashlib
import html
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import struct
import tempfile
import socket
import selectors
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import warnings
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/crystalfold-wbm")
CACHE = Path("/tmp/crystalfold-wbm-v1")
N = 256963
MAX_STEPS = 500
FMAX = 0.05
# Pinned Matbench Discovery 1.4.0 data and score convention.
FILES = {
    "phonon cells": (52179965,"0b149802835e260aa3ab0c7e3c88625b"),
    "phonon reference": (68221426,"e9a0addbe4d0c163fd66736e40f0408a"),
    "initial": (53161835,"b809f101dd42a745ec2baabe7eb16f11"),
    "metadata": (53161832,"655b7a9c368e136dd8747f1ef8002e7a"),
    "summary": (71653870,"e63906af07b0408ee3eaa7028aa02d27"),
    "elements": (40387775,"6e93b6f38d6e27d6c811d3cafb23a070"),
    "M3GNet 2026-11": (72034672,"71bbd5506edff2f2e7e29a85b4a8a227"),
    "M3GNet 2023-12": (52057535,"b309e4a28d8f91814e7fb7ca1160bc8c"),
}
DATA_HASH="65a7426e190ada3c94bb84b01f8ee637c53eeed3704ca361fffb6839daa7aece"
FORM="e_form_per_atom_mp2020_corrected"
HULL="e_above_hull_mp2020_corrected_ppd_mp"


def imports():
    global np, torch, nn, F
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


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


def atomic_json(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(path)


def file_md5(path):
    h=hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def fetch(name):
    import urllib.request
    fid,digest=FILES[name]
    path=CACHE/(f"{fid}.extxyz" if name=="phonon cells" else f"{fid}.gz")
    if path.exists() and file_md5(path)==digest: return path
    for base in ("https://ndownloader.figshare.com/files/","https://api.figshare.com/v2/file/download/"):
        try:
            with urllib.request.urlopen(base+str(fid),timeout=90) as src,path.with_suffix(".tmp").open("wb") as out:
                shutil.copyfileobj(src,out)
            if file_md5(path.with_suffix(".tmp"))!=digest: raise ValueError("Checksum mismatch")
            path.with_suffix(".tmp").replace(path)
            return path
        except (OSError,ValueError) as exc: last=exc
    raise RuntimeError(f"Could not download verified {name} file {fid}: {last}")


def index_inputs():
    from ase.data import atomic_numbers
    dest=CACHE/"initial-v1.sqlite"
    if dest.exists(): return
    tmp=dest.with_suffix(".partial")
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(tmp) as db:
        db.execute("create table crystals(id text primary key, geom text not null, metadata text)")
        with gzip.open(fetch("initial"),"rt") as src:
            for line in src:
                r=json.loads(line)
                s=r["initial_structure"]
                z=[]; frac=[]
                for site in s["sites"]:
                    species=site["species"]
                    if len(species)!=1 or species[0]["occu"]!=1: raise ValueError("Disordered WBM site")
                    z.append(atomic_numbers[species[0]["element"]])
                    frac.append(site["abc"])
                db.execute("insert into crystals(id,geom) values (?,?)",
                           (r["material_id"],json.dumps([z,s["lattice"]["matrix"],frac])))
        with gzip.open(fetch("metadata"),"rt") as src:
            for line in src:
                r=json.loads(line); entry=r["computed_structure_entry"]
                # Only DFT calculation settings for MP2020. No DFT coordinates or energies in model inputs.
                db.execute("update crystals set metadata=? where id=?",
                           (json.dumps([entry["parameters"],entry.get("data",{})]),r["material_id"]))
        if db.execute("select count(*),count(metadata) from crystals").fetchone()!=(N,N):
            raise RuntimeError("WBM input/metadata coverage mismatch")
    db.close()
    tmp.replace(dest)


WEIGHTS_URL="https://raw.githubusercontent.com/Rtx09x/mbdiscovery/bb836b8e459a25d0731c2a7708a9110dc8853bb6/crystalfold-best.pt"
WEIGHTS_SHA="7b056773a7ab404f6fc7cbea92753466723dcfe76d417279d0d8e9ba722fbd32"


def bootstrap(source):
    import urllib.request
    imports()
    if not torch.cuda.is_available(): raise RuntimeError("Select GPU T4 x2 in the Kaggle notebook.")
    status("Fetching validation-best weights")
    path=CACHE/"github-best.pt"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=WEIGHTS_SHA:
        with urllib.request.urlopen(WEIGHTS_URL,timeout=90) as resp: blob=resp.read()
        if hashlib.sha256(blob).hexdigest()!=WEIGHTS_SHA: raise RuntimeError("GitHub weights checksum mismatch")
        path.write_bytes(blob)
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["signature"]==(DATA_HASH,"cf-directional-256-v1",8,411)
    model=model_class()(ck["best_model"]["chem"].numpy(),ck["best_model"]["refs"].numpy())
    model.load_state_dict(ck["best_model"],strict=True)
    torch.save(model.state_dict(),CACHE/"weights.pt")
    atomic_json(CACHE/"checkpoint.json",dict(weights=WEIGHTS_SHA,checkpoint=WEIGHTS_URL,step=ck["step"],best=ck["best"]))
    status("Preparing official Matbench Discovery 1.4.0 runtime")
    uv=shutil.which("uv")
    if not uv:
        subprocess.run([sys.executable,"-m","pip","install","-q","uv"],check=True)
        uv=shutil.which("uv") or str(Path(sys.executable).with_name("uv"))
    env=dict(os.environ,CF_GPU_PY=sys.executable,CF_GPU_COUNT=str(torch.cuda.device_count()),
             MBD_CACHE_DIR=str(CACHE/"official-data"))
    py=CACHE/"official-env/bin/python"
    if not py.exists(): subprocess.run([uv,"venv","--python","3.14",str(py.parent.parent)],check=True)
    subprocess.run([uv,"pip","install","--python",str(py),"matbench-discovery==1.4.0","ase==3.30.0","greenlet>=3.3,<4"],check=True)
    target=Path(env["MBD_CACHE_DIR"])/"wbm/2026-11-19-wbm-summary.csv.gz"
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists(): os.link(fetch("summary"),target)
    os.execve(str(py),[str(py),"-I",str(source),"--official"],env)


def graph(s):
    from pymatgen.optimization.neighbors import find_points_in_spheres
    atoms=s["atoms"]
    cell=np.ascontiguousarray(atoms.cell.array)
    volume=abs(np.linalg.det(cell))
    if not math.isfinite(volume) or volume<0.05*len(atoms):
        raise ValueError("Invalid or collapsed relaxation cell")
    frac=atoms.get_scaled_positions(wrap=False)
    pos=np.ascontiguousarray(frac@cell)
    if not np.isfinite(pos).all(): raise ValueError("Invalid relaxation coordinates")
    cache=s.get("neighbors")
    if cache is not None:
        inv0,frac0,i,j,shift=cache
        # Lower bound on any previously excluded pair's new distance under
        # both cell strain and relative atomic motion (including periodic images).
        strain_min=np.linalg.svd(inv0@cell,compute_uv=False)[-1]
        motion=np.linalg.norm((frac-frac0)@cell,axis=1).max()
        if 6.5*strain_min-2*motion<=6.00001: cache=None
    if cache is None:
        i,j,shift,_=find_points_in_spheres(pos,pos,6.5,np.ones(3,dtype=np.int64),cell)
        keep=(i!=j)|np.any(shift!=0,axis=1)
        i,j,shift=i[keep],j[keep],shift[keep]
        s["neighbors"]=np.linalg.inv(cell),frac,i,j,shift
    # Keep the exact training cutoff in the model input. Only the candidate list is cached.
    images=shift@cell
    vec=pos[j]-pos[i]+images
    keep=np.einsum("ij,ij->i",vec,vec)<=36.
    return pos,cell,volume,i[keep],j[keep],images[keep]


def pack(states,graphs):
    b=len(states); n=max(len(s["atoms"]) for s in states)
    z=np.zeros((b,n),np.int64); pos=np.zeros((b,n,3),np.float32)
    cs=[]; vol=[]; src=[]; dst=[]; images=[]
    for k,(s,g) in enumerate(zip(states,graphs)):
        xyz,c,v,i,j,image=g
        z[k,:len(xyz)]=s["atoms"].numbers; pos[k,:len(xyz)]=xyz
        cs.append(c); vol.append(v); src.append(i+k*n); dst.append(j+k*n); images.append(image)
    i=np.concatenate(src)
    arrays=dict(z=z,pos=pos.reshape(-1,3),cell=np.asarray(cs,np.float32),volume=np.asarray(vol,np.float32),
                src=i,dst=np.concatenate(dst),image=np.concatenate(images).astype(np.float32),edge_mask=np.ones(len(i),np.float32))
    # The inverse deformation and volume are tiny compared with the neighbor graph.
    # Identity placeholders let exceptional cells use ASE's full CPU implementation.
    identity=np.eye(3)
    contexts=[state.get("filter_context") for state in states]
    arrays["log_deform"]=np.stack([ctx[2] if ctx else identity*0 for ctx in contexts])
    arrays["virial_transform"]=np.stack([ctx[3] if ctx else identity for ctx in contexts])
    return arrays


def cell_forces(log_deform,virial_transform,stress):
    # Adjoint of the exponential derivative. The upper right block gives all
    # nine cell forces together, including for nonsymmetric deformations.
    a=log_deform.transpose(-1,-2)
    g=stress.detach().double() @ virial_transform
    scale=g.abs().amax(dim=(-1,-2),keepdim=True).clamp_min(1.)
    upper=torch.cat((a,g/scale),dim=-1)
    lower=torch.cat((torch.zeros_like(a),a),dim=-1)
    return torch.matrix_exp(torch.cat((upper,lower),dim=-2))[:,:3,3:]*scale


def infer(model,arrays,device):
    batch={k:torch.from_numpy(v).to(device) for k,v in arrays.items()}
    with torch.enable_grad():
        e,f,stress=model(batch,False)
    cf=cell_forces(batch["log_deform"],batch["virial_transform"],stress)
    return [x.detach().cpu().numpy() for x in (e[:,-1],f,stress,cf)]


def prediction(s,energy,compat,refs,converged):
    from pymatgen.core import Structure
    from pymatgen.entries.computed_entries import ComputedStructureEntry
    a=s["atoms"]
    structure=Structure(a.cell.array,a.get_chemical_symbols(),a.get_scaled_positions())
    params,data=s["meta"]
    entry=ComputedStructureEntry(structure,energy,parameters=params,data=data)
    proc=compat.process_entry(entry,clean=True)
    value=None if proc is None else (proc.energy-sum(refs[x] for x in a.get_chemical_symbols()))/len(a)
    if value is not None and not math.isfinite(value): value=None
    packed=json.dumps([a.numbers.tolist(),a.cell.array.tolist(),a.get_scaled_positions().tolist()],separators=(",",":"))
    import zlib
    return (s["id"],value,energy,int(converged),s["steps"],None if value is not None else "MP2020 rejection",zlib.compress(packed.encode()))


def db_open(run):
    conn=sqlite3.connect(run/"results.sqlite",timeout=120)
    conn.execute("pragma busy_timeout=120000")
    return conn


def send_arrays(stream,arrays):
    # Length-prefixed metadata followed by contiguous buffers. This local pipe is
    # shared by different Python/NumPy versions; no pickle or ZIP encoding.
    arrays={key:np.ascontiguousarray(v) for key,v in arrays.items()}
    header=json.dumps([(key,v.dtype.str,v.shape) for key,v in arrays.items()]).encode()
    stream.write(struct.pack("<I",len(header)))
    stream.write(header)
    for value in arrays.values():
        if value.size: stream.write(memoryview(value).cast("B"))
    stream.flush()


def recv_arrays(stream):
    prefix=stream.read(4)
    if not prefix: return None
    if len(prefix)!=4: raise EOFError("Incomplete GPU message")
    length,=struct.unpack("<I",prefix)
    arrays={}
    for key,dtype,shape in json.loads(stream.read(length)):
        value=np.empty(shape,dtype=dtype)
        if value.size and stream.readinto(memoryview(value).cast("B"))!=value.nbytes:
            raise EOFError("Incomplete GPU array")
        arrays[key]=value
    return arrays


def ready_batches(selector):
    # Each producer has at most one outstanding request. A ready group can run
    # while the others build neighbor lists and advance their ASE optimizers.
    try:
        while selector.get_map():
            for key,_ in selector.select():
                arrays=recv_arrays(key.data)
                if arrays is not None:
                    yield key.data,arrays
                else:
                    selector.unregister(key.fileobj)
                    key.data.close()
                    key.fileobj.close()
    finally:
        selector.close()


def gpu_service(rank):
    imports()
    torch.set_num_threads(1)
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    state=torch.load(CACHE/"weights.pt",map_location="cpu",weights_only=True)
    model=model_class()(state["chem"].numpy(),state["refs"].numpy())
    model.load_state_dict(state);model.to(device).eval().requires_grad_(False)
    tick=time.monotonic()
    count=calls=0
    inference_time=0.
    sockets=[socket.socket(fileno=int(fd)) for fd in os.environ["CF_FEED_FDS"].split(",")]
    selector=selectors.DefaultSelector()
    for sock in sockets: selector.register(sock,selectors.EVENT_READ,sock.makefile("rwb"))
    for stream,arrays in ready_batches(selector):
        started=time.monotonic()
        try:
            e,f,s,cf=infer(model,arrays,device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache();send_arrays(stream,dict(oom=np.array(1)));continue
        send_arrays(stream,dict(e=e,f=f,s=s,cf=cf))
        count+=len(e);calls+=1
        inference_time+=time.monotonic()-started
        if time.monotonic()-tick>8:
            chip=dict(rank=rank,batch_mean=round(count/calls,1),eval_per_sec=round(count/(time.monotonic()-tick),1),
                      service_pct=round(100*inference_time/(time.monotonic()-tick)),allocated_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
            try: chip["utilization"]=int(torch.cuda.utilization(device))
            except Exception: pass
            atomic_json(CACHE/f"gpu-{rank}.json",chip);tick=time.monotonic()
            count=calls=0;inference_time=0.


class StopShard(BaseException):
    pass


def reuse_cell_gradients():
    # The official FIRE runner requests the same filtered gradient for stepping,
    # convergence and logging. Cache the upstream result on this fixed PES.
    from matbench_discovery.ase_relax import CELL_FILTERS
    from ase.filters import FrechetCellFilter
    class CachedFrechetCellFilter(FrechetCellFilter):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            from ase import __version__ as ase_version
            self._cf_scale=np.eye(3)*np.log(len(self.atoms))
            u=getattr(self,"_utility",None)
            self._cf_default=(ase_version=="3.30.0" and u is not None and u.mask3x3.all() and not u.scalar_pressure and
                              not u.hydrostatic_strain and not u.constant_volume)
            initial=self.atoms.cell.array
            log=np.zeros((3,3)) if self._cf_default and np.array_equal(initial,u.orig_cell) else None
            self._record_deformation(log)

        def _record_deformation(self,log):
            from ase.units import GPa
            a=self.atoms
            ctx=None
            if (self._cf_default and not a.constraints and log is not None
                    and np.linalg.norm(log)<=1):
                # After removing ASE’s scalar cell factor, this is log(F).
                # This bound keeps it on the principal logarithm branch.
                f=self._utility.deform_grad(a.cell)
                transform=(-a.cell.volume*GPa)*np.linalg.inv(f.T)
                ctx=(a.cell.array.copy(),f,log.copy(),transform)
            self._cf_context=ctx
            a.calc.filter_context=ctx

        def set_positions(self,new,**kwargs):
            super().set_positions(new,**kwargs)
            log=new[-3:]/self.exp_cell_factor-np.eye(3)*np.log(self.cell_factor)
            self._record_deformation(log if not kwargs else None)

        def _context(self):
            ctx=self._cf_context
            if ctx is not None and np.array_equal(ctx[0],self.atoms.cell.array):
                return ctx

        def get_positions(self):
            ctx=self._context()
            if ctx is None: return super().get_positions()
            pos=np.linalg.solve(ctx[1],self.atoms.positions.T).T
            return np.concatenate((pos,(ctx[2]+self._cf_scale)*self.exp_cell_factor))

        def get_forces(self,**kwargs):
            if kwargs: return super().get_forces(**kwargs)
            a=self.atoms
            key=(id(a.calc),a.positions.tobytes(),a.cell.array.tobytes(),a.numbers.tobytes())
            if getattr(self,"_cf_force_key",None)!=key:
                ctx=self._context()
                gradient=None
                if ctx is not None:
                    atomic=a.get_forces()
                    used,cell=getattr(a.calc,"filtered_result",(None,None))
                    if used is ctx and np.isfinite(cell).all():
                        gradient=np.concatenate((atomic@ctx[1],cell/self.exp_cell_factor))
                        self.stress=a.get_stress()
                self._cf_forces=super().get_forces().copy() if gradient is None else gradient
                self._cf_force_key=key
            return self._cf_forces.copy()
    CELL_FILTERS["FrechetCellFilter"]=CachedFrechetCellFilter


def worker(rank,run):
    global np
    import numpy as np
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import GPa
    from pymatgen.core import Structure
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedEntry
    from matbench_discovery.discovery import RelaxationSettings,run_discovery_shard
    from importlib.metadata import version
    from greenlet import greenlet,getcurrent
    reuse_cell_gradients()
    ids=(CACHE/f"ids-{rank}").read_text().splitlines()
    universe=(CACHE/"all-ids").read_text().splitlines()
    # Every official shard hashes the same ordered 256,963 IDs at startup.
    import matbench_discovery.discovery as discovery
    hash_ids=discovery.material_id_hash
    universe_hash=hash_ids(universe)
    discovery.material_id_hash=lambda ids: universe_hash if ids is universe else hash_ids(ids)
    with gzip.open(fetch("elements"),"rt") as src:
        refs={k:ComputedEntry.from_dict(v).energy_per_atom for k,v in json.load(src).items()}
    compat=MaterialsProject2020Compatibility()
    import multiprocessing
    # The official worker has no CUDA context. Fork its CPU-only ASE state before
    # starting any threads. Each group can then build its next batch on its own core.
    ctx=multiprocessing.get_context("fork")
    canceled=ctx.Event()
    settings=RelaxationSettings()
    batch_size=128
    max_lanes=2*batch_size
    lanes=min(max_lanes,len(ids))
    class MaterialMap:
        def __init__(self,conn): self.conn=conn
        def __getitem__(self,mid):
            geom=self.conn.execute("select geom from crystals where id=?",(mid,)).fetchone()[0]
            z,cell,frac=json.loads(geom)
            a=Atoms(numbers=z,cell=cell,scaled_positions=frac,pbc=True)
            a.info["material_id"]=mid
            return a
    class CrystalCalculator(Calculator):
        implemented_properties=["energy","forces","stress"]

        def check_state(self,atoms,tol=1e-15):
            # All three predictions are calculated together. ASE asks for each
            # separately at identical coordinates, including during FIRE logging.
            prior=self.atoms
            if (prior is not None and atoms.arrays.keys()==prior.arrays.keys()=={"positions","numbers"}
                    and np.array_equal(atoms.positions,prior.positions)
                    and np.array_equal(atoms.cell.array,prior.cell.array)
                    and np.array_equal(atoms.numbers,prior.numbers)
                    and np.array_equal(atoms.pbc,prior.pbc)):
                return []
            return super().check_state(atoms,tol)

        def calculate(self,atoms=None,properties=None,system_changes=all_changes):
            if canceled.is_set(): raise StopShard()
            super().calculate(atoms,properties,system_changes)
            if getattr(self,"neighbor_id",None)!=atoms.info.get("material_id"):
                self.neighbor_cache={}
                self.neighbor_id=atoms.info.get("material_id")
            state=self.neighbor_cache
            state["atoms"]=self.atoms
            ctx=getattr(self,"filter_context",None)
            state["filter_context"]=ctx if ctx is not None and np.array_equal(ctx[0],atoms.cell.array) else None
            g=graph(state)
            # Suspend just this optimizer, in its producer thread, until its
            # group has a force request from every live crystal.
            answer=getcurrent().parent.switch((state,g))
            if isinstance(answer,Exception): raise answer
            e,forces,s,cell=answer
            self.filtered_result=(state["filter_context"],cell)
            self.results=dict(energy=float(e),forces=forces.astype(float),stress=s.astype(float)*GPa)
    def lane(i,path):
        conn=sqlite3.connect(f"file:{CACHE}/initial-v1.sqlite?mode=ro",uri=True)
        try:
            run_discovery_shard(calculator=CrystalCalculator(),model_key="crystalfold",
                atoms_by_id=MaterialMap(conn),assigned_material_ids=ids[i::lanes],shard_path=str(path),
                shard_index=rank*max_lanes+i,n_shards=int(os.environ["CF_GPU_COUNT"])*max_lanes,
                settings=settings,dataset_material_ids=universe,
                runtime=dict(device="cuda",backend="external-pytorch",hardware="NVIDIA GPU",versions={"matbench-discovery":version("matbench-discovery")}))
        finally: conn.close()
    def producer(indices,paths,sock):
        # Two groups per GPU: one can advance ASE while the other is in inference.
        stream=sock.makefile("rwb")
        active=[greenlet(lambda i=i: lane(i,paths[i])) for i in indices]
        answers=[None]*len(active)
        first=True
        try:
            while active and not canceled.is_set():
                waiting=[]; jobs=[]
                for task,answer in zip(active,answers):
                    if canceled.is_set(): return
                    job=task.switch() if first else task.switch(answer)
                    if not task.dead:
                        waiting.append(task);jobs.append(job)
                if not jobs: return
                first=False
                answers=batch(jobs,stream)
                active=waiting
        except StopShard:
            if not canceled.is_set(): raise
        finally:
            for task in active:
                if not task.dead:
                    try: task.throw(StopShard)
                    except StopShard: pass
            stream.close()
            sock.close()

    def batch(jobs,stream):
        arrays=pack([x[0] for x in jobs],[x[1] for x in jobs])
        send_arrays(stream,arrays)
        ans=recv_arrays(stream)
        if ans is None: raise RuntimeError("CUDA worker exited; see GPU log")
        if "oom" in ans:
            if len(jobs)==1: raise RuntimeError("A single crystal exceeds GPU memory")
            mid=len(jobs)//2
            return batch(jobs[:mid],stream)+batch(jobs[mid:],stream)
        answers=[]
        for idx,(state,_) in enumerate(jobs):
            e=ans["e"][idx]; f=ans["f"][idx,:len(state["atoms"])]; s=ans["s"][idx]
            if not all(np.isfinite(x).all() for x in (e,f,s)):
                answers.append(ValueError("Nonfinite model prediction"))
            else: answers.append((e,f,s,ans["cf"][idx]))
        return answers
    def harvest(paths,offsets,db,inputs):
        rows=[]
        for i,path in enumerate(paths):
            if not path.exists(): continue
            with path.open("rb") as stream:
                stream.seek(offsets[i])
                for line in stream:
                    if not line.endswith(b"\n"): break
                    record=json.loads(line)
                    offsets[i]=stream.tell()
                    if record["type"]!="record": continue
                    mid=record["material_id"]
                    if record["structure"] is None:
                        rows.append((mid,None,None,0,record["n_steps"],record["error"],None));continue
                    a=Structure.from_dict(record["structure"]).to_ase_atoms()
                    meta=json.loads(inputs.execute("select metadata from crystals where id=?",(mid,)).fetchone()[0])
                    rows.append(prediction(dict(id=mid,steps=record["n_steps"],atoms=a,meta=meta),
                                           record["energy"],compat,refs,record["converged"]))
        if rows:
            with db: db.executemany("insert into predictions values(?,?,?,?,?,?,?)",rows)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        paths=[Path(tmp)/f"shard-{i}.jsonl" for i in range(lanes)]
        offsets=[0]*lanes
        finished=threading.Event()
        def save_finished():
            db=db_open(run)
            inputs=sqlite3.connect(f"file:{CACHE}/initial-v1.sqlite?mode=ro",uri=True)
            try:
                while not finished.wait(2):
                    harvest(paths,offsets,db,inputs)
                harvest(paths,offsets,db,inputs)
            finally:
                db.close();inputs.close()
        groups=[range(i,min(i+batch_size,lanes)) for i in range(0,lanes,batch_size)]
        # Pass one socket per independent producer straight to the CUDA process.
        # There is no parent-side repacking or forwarding of neighbor arrays.
        children=[]
        sockets=[]
        gpu=None
        try:
            for group in groups:
                gpu_end,cpu_end=socket.socketpair()
                child=ctx.Process(target=producer,args=(group,paths,cpu_end))
                child.start()
                cpu_end.close()
                children.append(child)
                sockets.append(gpu_end)
            fds=[sock.fileno() for sock in sockets]
            env=dict(os.environ,CF_FEED_FDS=",".join(map(str,fds)))
            gpu=subprocess.Popen([os.environ["CF_GPU_PY"],__file__,"--gpu",str(rank)],
                                 pass_fds=fds,env=env)
            for sock in sockets: sock.close()
            with ThreadPoolExecutor(max_workers=1) as writer:
                saved=writer.submit(save_finished)
                try:
                    while any(child.is_alive() for child in children):
                        if (CACHE/"stop").exists(): canceled.set()
                        if saved.done(): saved.result()
                        if any(child.exitcode not in (0,None) for child in children):
                            raise RuntimeError("A crystal feeder exited unexpectedly")
                        if gpu.poll() not in (None,0): raise RuntimeError("CUDA service failed")
                        time.sleep(.1)
                    if any(child.exitcode for child in children): raise RuntimeError("Crystal feeder failed")
                finally:
                    finished.set()
                saved.result()
        finally:
            canceled.set()
            for sock in sockets: sock.close()
            for child in children:
                child.join(timeout=2)
                if child.is_alive(): child.terminate();child.join()
            if gpu is not None:
                gpu.wait(timeout=30)
                if gpu.returncode: raise RuntimeError("CUDA service failed")



def references():
    import pandas as pd
    ref=pd.read_csv(fetch("summary"),usecols=["material_id",FORM,HULL,"unique_prototype"]).set_index("material_id")
    if not ref.index.is_unique or len(ref)!=N: raise ValueError("WBM reference coverage mismatch")
    for label in ("M3GNet 2026-11","M3GNet 2023-12"):
        try: baseline=fetch(label)
        except RuntimeError: continue
        pred=pd.read_csv(baseline).set_index("material_id")
        if not pred.index.is_unique or not pred.index.isin(ref.index).all(): raise ValueError("M3GNet ID mismatch")
        col="e_form_per_atom" if "e_form_per_atom" in pred else "e_form_per_atom_m3gnet"
        ref["baseline"]=pred[col]
        return ref,label
    return ref,None


def snapshot(db,ref,label):
    import pandas as pd
    from matbench_discovery.metrics.discovery import prepare_model_predictions,calc_discovery_metrics
    from matbench_discovery.enums import TestSubset
    df=pd.read_sql_query("select id,formation,converged,error from predictions",db,index_col="id")
    frame=ref.loc[df.index]
    subsets={"Unique prototypes":TestSubset.uniq_protos,"Full WBM":TestSubset.full_test_set}
    scores={name:dict(n=int(frame.unique_prototype.sum()) if name=="Unique prototypes" else len(frame)) for name in subsets}
    if len(frame):
        models={"CrystalFold":df.formation.astype(float).round(4)}
        if label: models[label]=frame.baseline
        prevalence=float((ref.loc[ref.unique_prototype,HULL]<=0).mean())
        for name,series in models.items():
            x,preds=prepare_model_predictions(frame,series)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                result=calc_discovery_metrics(x,preds,uniq_proto_prevalence=prevalence)
            for title,subset in subsets.items():
                metrics=result[subset]
                scores[title][name]={k:(float(v) if math.isfinite(v) else None) for k,v in metrics.items()}
                sel=preds.loc[frame.unique_prototype] if title=="Unique prototypes" else preds
                scores[title][name]["missing"]=int(sel.isna().sum())
    return dict(attempted=len(df),converged=int(df.converged.sum()),failures=int(df.error.notna().sum()),scores=scores)


def export(db,run):
    import zlib
    from pymatgen.core import Structure
    with gzip.open(run/"discovery.csv.gz.tmp","wt",newline="") as out,gzip.open(run/"relaxations.jsonl.gz.tmp","wt") as geo:
        writer=csv.writer(out)
        writer.writerow(["material_id","e_form_per_atom","energy","converged","n_steps","error"])
        for mid,form,e,ok,steps,err,packed in db.execute("select * from predictions order by id"):
            writer.writerow([mid,round(form,4) if form is not None else None,e,bool(ok),steps,err])
            if packed:
                z,cell,frac=json.loads(zlib.decompress(packed))
                struct=Structure(cell,z,frac)
                geo.write(json.dumps(dict(material_id=mid,structure=struct.as_dict(),energy=e,
                                          converged=bool(ok),n_steps=steps),separators=(",",":"))+"\n")
    for name in ("discovery.csv.gz","relaxations.jsonl.gz"):
        (run/(name+".tmp")).replace(run/name)


def status(stage,**fields):
    atomic_json(CACHE/"board.json",dict(stage=stage,**fields))


def geometry_scores(run):
    import zlib
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from matbench_discovery.metrics.geo_opt import RMSD_AUC_CUTOFF

    matcher=StructureMatcher(stol=1.0,scale=False)
    with db_open(run) as db, gzip.open(fetch("metadata"),"rt") as reference:
        done={mid for mid, in db.execute("select id from geometry_scores")}
        rows=[]
        for line in reference:
            if (CACHE/"stop").exists(): break
            record=json.loads(line)
            mid=record["material_id"]
            if mid in done: continue
            packed,=db.execute("select geometry from predictions where id=?",(mid,)).fetchone()
            rmsd=None
            if packed:
                z,cell,frac=json.loads(zlib.decompress(packed))
                pred=Structure(cell,z,frac)
                truth=Structure.from_dict(record["computed_structure_entry"]["structure"])
                match=matcher.get_rms_dist(pred,truth)
                if match is not None: rmsd=float(match[0])
            value=0. if rmsd is None else max(0.,1-rmsd/RMSD_AUC_CUTOFF)
            rows.append((mid,rmsd,value))
            if len(rows)==128:
                with db: db.executemany("insert into geometry_scores values(?,?,?)",rows)
                rows.clear()
        with db: db.executemany("insert into geometry_scores values(?,?,?)",rows)


def conductivity_scores(rank,run):
    import pandas as pd
    import zlib
    from matbench_discovery import json_ready
    global np
    import numpy as np
    from ase.calculators.calculator import Calculator,all_changes
    from ase.units import GPa
    from matbench_discovery.enums import Key
    from matbench_discovery.metrics.phonons import calc_kappa_metrics_from_dfs
    from matbench_discovery.phonons import read_kappa_json
    from matbench_discovery.phonons.adapters import StandardKappaAdapter
    from matbench_discovery.phonons.pipeline import KappaSettings,calculate_kappa_for_structure,load_phonondb_atoms

    structures=load_phonondb_atoms(str(fetch("phonon cells")),model_key="crystalfold")
    reference=read_kappa_json(str(fetch("phonon reference")))
    if set(reference.index)!=set(structures): raise ValueError("PhononDB reference IDs differ")
    settings=KappaSettings(save_forces=False)
    gpu_end,cpu_end=socket.socketpair()
    fd=gpu_end.fileno()
    gpu=subprocess.Popen([os.environ["CF_GPU_PY"],__file__,"--gpu",str(rank)],pass_fds=[fd],
                         env=dict(os.environ,CF_FEED_FDS=str(fd)))
    gpu_end.close()
    class PhononCalculator(Calculator):
        implemented_properties=["energy","forces","stress"]
        def calculate(self,atoms=None,properties=None,system_changes=all_changes):
            if (CACHE/"stop").exists(): raise StopShard()
            super().calculate(atoms,properties,system_changes)
            state={"atoms":self.atoms}
            send_arrays(stream,pack([state],[graph(state)]))
            ans=recv_arrays(stream)
            if ans is None or "oom" in ans: raise RuntimeError("Phonon GPU request failed")
            self.results=dict(energy=float(ans["e"][0]),forces=ans["f"][0].astype(float),
                              stress=ans["s"][0].astype(float)*GPa)
    try:
        with cpu_end.makefile("rwb") as stream, db_open(run) as db:
            ids=sorted(structures)[rank::int(os.environ["CF_GPU_COUNT"])]
            for mid in ids:
                if (CACHE/"stop").exists(): break
                if db.execute("select 1 from conductivity_scores where id=?",(mid,)).fetchone(): continue
                result=calculate_kappa_for_structure(atoms=structures[mid],calculator=PhononCalculator(),
                                                     adapter=StandardKappaAdapter(),settings=settings)
                if gpu.poll() is not None: raise RuntimeError("Phonon inference process exited")
                if result.error and ("Phonon GPU request failed" in result.error or "ModuleNotFoundError" in result.error):
                    raise RuntimeError(result.error)
                frame=pd.DataFrame([result.result]).set_index(str(Key.mat_id))
                scored=calc_kappa_metrics_from_dfs(frame,reference)
                value=float(scored.loc[mid,Key.srme])
                if not math.isfinite(value) or not 0<=value<=2: raise ValueError("Invalid thermal score")
                record=json.dumps(json_ready(result.result,nan_to_none=True),separators=(",",":"),allow_nan=False)
                with db: db.execute("insert into conductivity_scores values(?,?,?,?)",
                                    (mid,value,result.error,zlib.compress(record.encode())))
    except StopShard:
        pass
    finally:
        cpu_end.close()
        gpu.wait(timeout=30)


def cps_status(db,data):
    f1=data["scores"]["Unique prototypes"].get("CrystalFold",{}).get("F1")
    ng,geo=db.execute("select count(*),avg(value) from geometry_scores").fetchone()
    nk,kappa=db.execute("select count(*),avg(value) from conductivity_scores").fetchone()
    complete=data["attempted"]==N and ng==N and nk==103
    cps=None if not complete or f1 is None else .5*f1+.1*geo+.4*(1-kappa/2)
    return dict(score=cps,f1=f1,geo=geo,geo_count=ng,kappa=kappa,kappa_count=nk)


def finish_cps(source,run,db,data,label):
    if data["cps"]["score"] is not None: return
    tasks=[]
    if data["cps"]["geo_count"]<N: tasks.append(["--geometry",str(run)])
    if data["cps"]["kappa_count"]<103:
        fetch("phonon cells");fetch("phonon reference")
        tasks.extend(["--conductivity",str(i),str(run)] for i in range(int(os.environ["CF_GPU_COUNT"])))
    processes=[]
    try:
        for args in tasks: processes.append(subprocess.Popen([sys.executable,"-I",str(source),*args]))
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None,0) for p in processes): raise RuntimeError("CPS evaluation worker failed")
            data["cps"]=cps_status(db,data)
            status("Scoring geometry and thermal conductivity",**data,baseline=label)
            if (CACHE/"stop").exists(): break
            time.sleep(3)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    data["cps"]=cps_status(db,data)
    if not (CACHE/"stop").exists() and (any(p.returncode for p in processes) or data["cps"]["score"] is None):
        raise RuntimeError("Incomplete geometry or PhononDB coverage")


def controller(source):
    global np
    import numpy as np
    import random
    from importlib.metadata import version
    count=int(os.environ["CF_GPU_COUNT"])
    info=json.loads((CACHE/"checkpoint.json").read_text())
    status("Loading WBM ground truth and comparison predictions")
    ref,label=references()
    fetch("elements")
    settings=dict(weights=info["weights"],protocol="matbench-discovery-1.4.0-shards-v1",max_steps=MAX_STEPS,fmax=FMAX,
                  optimizer="ASE FIRE + FrechetCellFilter",ase=version("ase"),pymatgen=version("pymatgen"),
                  summary=FILES["summary"][1],initial=FILES["initial"][1])
    key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    run=OUTPUT/key[:20]
    run.mkdir(parents=True,exist_ok=True)
    manifest=run/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["settings"]!=settings:
        raise ValueError("Different evaluation already uses this output folder")
    atomic_json(manifest,dict(settings=settings,checkpoint=info,baseline=label,baseline_md5=FILES[label][1] if label else None))
    status("Indexing WBM starting structures and correction metadata",baseline=label)
    index_inputs()
    db=db_open(run)
    with db:
        db.execute("create table if not exists predictions(id text primary key, formation real, energy real, converged integer, steps integer, error text, geometry blob)")
        for table in ("geometry_scores","conductivity_scores"):
            fields="rmsd real,value real not null" if table=="geometry_scores" else "value real not null,error text,record blob not null"
            db.execute(f"create table if not exists {table}(id text primary key,{fields})")
        # The dashboard scans this narrow index instead of reading compressed structures.
        db.execute("create index if not exists dashboard on predictions(id,formation,converged,error)")
    for old in INPUT.rglob("manifest.json"):
        if old.parent.name!=run.name or not (old.parent/"results.sqlite").is_file(): continue
        if json.loads(old.read_text()).get("settings")!=settings: continue
        db.execute("attach database ? as old",(str(old.parent/"results.sqlite"),))
        with db:
            for table in ("predictions","geometry_scores","conductivity_scores"):
                if db.execute("select 1 from old.sqlite_master where type='table' and name=?",(table,)).fetchone():
                    db.execute(f"insert or ignore into {table} select * from old.{table}")
        db.execute("detach database old")
    done={x[0] for x in db.execute("select id from predictions")}
    if not done.issubset(ref.index): raise ValueError("Foreign IDs in resumed evaluation")
    todo=sorted(set(ref.index)-done)
    random.Random(411).shuffle(todo)
    (CACHE/"all-ids").write_text("\n".join(ref.index))
    count=min(count,len(todo))
    start=time.monotonic()
    procs=[]; logs=[]
    try:
        for rank in range(count):
            (CACHE/f"ids-{rank}").write_text("\n".join(todo[rank::count]))
            log=(run/f"gpu-{rank}.log").open("w")
            logs.append(log)
            procs.append(subprocess.Popen([sys.executable,"-I",str(source),"--worker",str(rank),str(run)],stdout=log,stderr=subprocess.STDOUT))
        while True:
            for rank,p in enumerate(procs):
                if p.poll() not in (None,0):
                    raise RuntimeError(f"GPU {rank} failed:\n"+(run/f"gpu-{rank}.log").read_text(errors="replace")[-3000:])
            running=any(p.poll() is None for p in procs)
            data=snapshot(db,ref,label)
            data["cps"]=cps_status(db,data)
            n=data["attempted"]; rate=(n-len(done))/max(1,time.monotonic()-start)
            gpu=[json.loads(p.read_text()) for p in sorted(CACHE.glob("gpu-*.json"))]
            status("Relaxing and scoring" if running else "Finishing",**data,baseline=label,
                   gpus=count,workers=gpu,per_hour=round(3600*rate),eta_hours=round((N-n)/rate/3600,2) if rate>0 else None)
            if not running:
                user_stopped=(CACHE/"stop").exists()
                break
            time.sleep(12)
    finally:
        if any(p.poll() is None for p in procs): (CACHE/"stop").touch()
        for p in procs:
            if p.poll() is None:
                try: p.wait(timeout=30)
                except subprocess.TimeoutExpired: p.terminate(); p.wait()
        for log in logs: log.close()
    complete=data["attempted"]==N
    if not complete and not user_stopped: raise RuntimeError("Incomplete WBM coverage without a requested stop")
    if complete:
        status("Exporting predictions and relaxed structures",**data,baseline=label)
        export(db,run)
        if not user_stopped: finish_cps(source,run,db,data,label)
        complete=data["cps"]["score"] is not None
        if complete:
            import zlib
            tmp=run/"phonondb-103.json.gz.tmp"
            with gzip.open(tmp,"wb") as out:
                out.write(b"[")
                for index,(blob,) in enumerate(db.execute("select record from conductivity_scores order by id")):
                    if index: out.write(b",")
                    out.write(zlib.decompress(blob))
                out.write(b"]")
            tmp.replace(run/"phonondb-103.json.gz")
    db.close()
    atomic_json(run/"scores.json",dict(complete=complete,baseline=label,**data))
    status("Evaluation complete" if complete else "Paused · finished crystals saved",**data,baseline=label)


def render_board(d):
    esc=lambda v:html.escape(str(v))
    def metric(value,percent=False):
        if value is None: return "—"
        return f"{100*value:.1f}%" if percent else f"{value:.4f}"
    n=d.get("attempted",0)
    parts=["<style>.cfwb{font:14px system-ui;background:#12201e;color:#eaf4ee;padding:18px;border-radius:12px;max-width:860px}"
        ".cfwb h3,.cfwb h4{margin:4px 0 8px;color:#f0fff9}.cfwb section{margin:14px 0}.cfwb progress{width:100%;height:8px;accent-color:#83dcb2}"
        ".cfwb table{width:100%;border-collapse:collapse;color:inherit;font-size:13px}.cfwb th,.cfwb td{text-align:right;padding:5px;border-bottom:1px solid #30453f}"
        ".cfwb th:first-child,.cfwb td:first-child{text-align:left}.cfwb small{color:#bad0c7}</style><div class='cfwb'>",
        "<h3>CrystalFold · WBM Discovery</h3>",esc(d["stage"])]
    if "attempted" in d:
        parts.append(f"<section><b>{n:,} / {N:,}</b> crystals · {100*n/N:.1f}%<progress max='{N}' value='{n}'></progress>")
        parts.append(f"<small>{d['converged']:,} converged · {d['failures']:,} errors")
        if "per_hour" in d:
            eta=d.get("eta_hours")
            parts.append(f" · {d['per_hour']:,} crystals/h · ETA {eta if eta is not None else '—'} h")
        parts.append("</small></section>")
        if cps:=d.get("cps"):
            score=metric(cps["score"]) if cps["score"] is not None else "Pending"
            parts.append(f"<section><h4>Homepage CPS · {score}</h4>"
                         f"Discovery F1 (50%) {metric(cps['f1'])} · Geometry AUC (10%) {metric(cps['geo'])} "
                         f"({cps['geo_count']:,}/{N:,}) · Thermal κ-SRME (40%) {metric(cps['kappa'])} "
                         f"({cps['kappa_count']}/103)</section>")
        for model in ["CrystalFold",d.get("baseline")]:
            if not model: continue
            heading="CrystalFold scores" if model=="CrystalFold" else esc(model)+" comparison · same crystals"
            parts.append("<section><h4>"+heading+"</h4><table><tr><th>Subset</th><th>IDs</th><th>F1</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>MAE¹</th><th>Missing</th></tr>")
            for subset,values in d["scores"].items():
                m=values.get(model,{})
                cols=[metric(m.get(k),k in ("Accuracy","Precision","Recall")) for k in ("F1","Accuracy","Precision","Recall","MAE")]
                parts.append("<tr><td>"+esc(subset)+"</td><td>"+f"{values['n']:,}"+"</td>"+"".join("<td>"+v+"</td>" for v in cols)+f"<td>{m.get('missing','—')}</td></tr>")
            parts.append("</table></section>")
        parts.append("<small>¹ Formation-energy error in eV/atom. Scores are provisional until all IDs finish.</small>")
        if not d.get("baseline"): parts.append("<p>Comparison predictions unavailable.</p>")
    if d.get("workers"):
        parts.append("<section><h4>Hardware</h4>")
        parts.append("<table><tr><th>Device</th><th>GPU use</th><th>Crystals/call</th><th>Force evaluations/s</th><th>Service busy¹</th><th>Peak GiB</th></tr>")
        for c in d["workers"]:
            parts.append(f"<tr><td>GPU {c['rank']}</td><td>{c.get('utilization','—')}%</td><td>{c['batch_mean']}</td><td>{c['eval_per_sec']}</td><td>{c['service_pct']}%</td><td>{c['allocated_GiB']}</td></tr>")
        parts.append("</table><small>¹ Time the inference process spends evaluating and returning batches.</small>")
        parts.append("</section>")
    return "".join(parts)+"</div>"


def notebook():
    from IPython.display import HTML,display
    import fcntl
    OUTPUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
    lock=(CACHE/"writer.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for path in [CACHE/"stop",CACHE/"board.json",*CACHE.glob("gpu-*.json")]: path.unlink(missing_ok=True)
    ip=get_ipython()
    current=ip.kernel.get_parent().get("content",{}).get("code","")
    source=CACHE/"wbm_runner.py"
    current_file=Path(globals().get("__file__",""))
    file_code=current_file.read_text() if current_file.is_file() and current_file.suffix==".py" else ""
    code=next((s for s in [file_code,current,*reversed(ip.history_manager.input_hist_raw)]
               if "def model_class():" in s and "def index_inputs():" in s and "def gpu_service(" in s),None)
    if not code: raise RuntimeError("Run the downloaded file with %run or paste it in one cell.")
    source.write_text(code)
    board=display(HTML("<b>CrystalFold WBM</b> · Starting"),display_id=True)
    def paint():
        f=CACHE/"board.json"
        if not f.exists(): return
        d=json.loads(f.read_text())
        board.update(HTML(render_board(d)))
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TQDM_DISABLE="1",PYTHONUNBUFFERED="1")
    log=OUTPUT/"setup.log"
    with log.open("w") as out:
        proc=subprocess.Popen([sys.executable,str(source),"--control"],env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while proc.poll() is None: paint(); time.sleep(4)
        except KeyboardInterrupt:
            (CACHE/"stop").touch()
            proc.wait()
        finally:
            paint(); lock.close()
    if proc.returncode: raise RuntimeError(log.read_text(errors="replace")[-4000:])


if __name__=="__main__":
    if "--worker" in sys.argv: worker(int(sys.argv[-2]),Path(sys.argv[-1]))
    elif "--geometry" in sys.argv: geometry_scores(Path(sys.argv[-1]))
    elif "--conductivity" in sys.argv: conductivity_scores(int(sys.argv[-2]),Path(sys.argv[-1]))
    elif "--gpu" in sys.argv: gpu_service(int(sys.argv[-1]))
    elif "--official" in sys.argv: controller(Path(__file__).resolve())
    elif "--control" in sys.argv: bootstrap(Path(__file__).resolve())
    else: notebook()
