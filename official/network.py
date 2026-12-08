"""CrystalFold inference network matching the validation-best checkpoint."""
import math

import torch
from torch import nn
from torch.nn import functional as F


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
