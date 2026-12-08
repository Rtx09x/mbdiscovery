"""CrystalFold ASE calculator for the shared Matbench Discovery runners."""
from collections import Counter, OrderedDict
import hashlib
import os
from pathlib import Path
import warnings

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list
from ase.units import GPa
from pymatgen.optimization.neighbors import find_points_in_spheres

from .network import model_class

WEIGHTS_SHA = "7b056773a7ab404f6fc7cbea92753466723dcfe76d417279d0d8e9ba722fbd32"


class CrystalFoldCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, device, dtype, checkpoint):
        super().__init__()
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != WEIGHTS_SHA:
            raise ValueError("CrystalFold checkpoint checksum mismatch")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["best_model"]
        self.device = torch.device(device)
        self.precision = getattr(torch, dtype)
        self.network = model_class()(state["chem"].numpy(), state["refs"].numpy())
        self.network.load_state_dict(state, strict=True)
        self.network.to(self.device, self.precision).eval().requires_grad_(False)
        self.neighbors = None
        self.graphs = OrderedDict()
        self.shape_hits = Counter()
        self.use_capture = self.device.type == "cuda" and os.environ.get("CF_DISABLE_CAPTURE") != "1"

    def geometry(self, atoms, reuse):
        cell = atoms.cell.array
        pos = np.ascontiguousarray(atoms.positions)
        if not atoms.pbc.all():
            i, j, shifts = neighbor_list("ijS", atoms, 6.0)
            return pos, i, j, shifts @ cell
        cache = self.neighbors if reuse else None
        frac = atoms.get_scaled_positions(wrap=False)
        if cache is not None and len(frac) == len(cache[1]):
            inv0, frac0, i, j, shift = cache
            stretch = np.linalg.svd(inv0 @ cell, compute_uv=False)[-1]
            motion = np.linalg.norm((frac-frac0) @ cell, axis=1).max()
            if 6.5*stretch-2*motion <= 6.00001:
                cache = None
        else:
            cache = None
        if cache is None:
            radius = 6.5 if reuse else 6.0
            i, j, shift, _ = find_points_in_spheres(pos, pos, radius, np.ones(3, dtype=np.int64), cell)
            keep = (i != j) | np.any(shift != 0, axis=1)
            i, j, shift = i[keep], j[keep], shift[keep]
            if reuse:
                self.neighbors = np.linalg.inv(cell), frac, i, j, shift
        image = shift @ cell
        vec = pos[j]-pos[i]+image
        keep = np.einsum("ij,ij->i", vec, vec) <= 36.
        return pos, i[keep], j[keep], image[keep]

    def tensors(self, structures, replay):
        b = len(structures)
        n = max(map(len, structures))
        dtype = np.float32 if self.precision == torch.float32 else np.float64
        z = np.zeros((b,n), np.int64)
        pos = np.zeros((b,n,3), dtype)
        src, dst, images = [], [], []
        for k, atoms in enumerate(structures):
            xyz, i, j, image = self.geometry(atoms, reuse=b==1)
            pos[k,:len(atoms)] = xyz
            z[k,:len(atoms)] = atoms.numbers
            src.append(i+k*n)
            dst.append(j+k*n)
            images.append(image)
        src, dst, images = np.concatenate(src), np.concatenate(dst), np.concatenate(images)
        size = len(src)
        padding = (-size) % 64 if replay else 0
        volume = [a.cell.volume if a.cell.rank == 3 else 1. for a in structures]
        batch = dict(z=z,pos=pos.reshape(-1,3),cell=np.array([a.cell.array for a in structures],dtype),
                     volume=np.array(volume,dtype),src=np.pad(src,(0,padding)),dst=np.pad(dst,(0,padding)),
                     image=np.pad(images.astype(dtype),((0,padding),(0,0))),
                     edge_mask=np.pad(np.ones(size,dtype),(0,padding)))
        return {k:torch.from_numpy(v).to(self.device, non_blocking=True) for k,v in batch.items()}

    def forward(self, batch):
        with torch.enable_grad():
            energy, forces, stress = self.network(batch, False)
        return torch.cat((energy[:,-1:].detach(),forces.flatten(1),stress.flatten(1)), dim=1)

    def predict(self, structures):
        replay = self.use_capture and len(structures)==1 and len(structures[0])<=128
        batch = self.tensors(structures, replay)
        key = (batch["z"].shape[1],batch["src"].numel())
        if replay and key in self.graphs:
            graph, static, values = self.graphs[key]
            for k, dest in static.items():
                dest.copy_(batch[k])
            graph.replay()
            self.graphs.move_to_end(key)
        else:
            values = self.forward(batch)
            if replay and key[1]<=8192:
                self.shape_hits[key] += 1
                if self.shape_hits[key] == 8:
                    try:
                        if len(self.graphs)>=3:
                            self.graphs.popitem(last=False)
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            self.forward(batch)
                        torch.cuda.current_stream().wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph,stream=stream):
                            captured = self.forward(batch)
                        graph.replay()
                        torch.testing.assert_close(captured,values,atol=3e-5,rtol=1e-4)
                        self.graphs[key] = (graph,batch,captured)
                    except (RuntimeError,AssertionError) as exc:
                        self.use_capture = False
                        self.graphs.clear()
                        warnings.warn(f"CUDA graph replay disabled; using eager inference: {exc}", stacklevel=2)
        values = values.cpu().numpy()
        n = batch["z"].shape[1]
        return values[:,0], values[:,1:1+3*n].reshape(-1,n,3), values[:,-9:].reshape(-1,3,3)

    def batch_forces(self, structures):
        try:
            return self.predict(structures)[1]
        except torch.cuda.OutOfMemoryError:
            if len(structures)==1:
                raise
        torch.cuda.empty_cache()
        mid = len(structures)//2
        return np.concatenate((self.batch_forces(structures[:mid]),self.batch_forces(structures[mid:])))

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        energy, forces, stress = self.predict([self.atoms])
        self.results = dict(energy=float(energy[0]),forces=forces[0].astype(float),
                            stress=stress[0].astype(float)*GPa)


def make_calculator(device, dtype="float32", checkpoint=None):
    return CrystalFoldCalculator(device, dtype, checkpoint)
