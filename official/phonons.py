from matbench_discovery.phonons.adapters.standard import StandardPhononAdapter
from matbench_discovery.phonons.thermal_conductivity import batched_displacement_forces


class CrystalFoldPhononAdapter(StandardPhononAdapter):
    name = "crystalfold"

    def calc_fc3(self, phono3py, calculator, settings, *, max_evaluations=None):
        n = len(phono3py.supercell)
        size = max(1, settings.max_atoms_per_batch//n) if settings.max_atoms_per_batch else settings.batch_size
        forces = batched_displacement_forces(
            phono3py.supercells_with_displacements, calculator.batch_forces,
            batch_size=size, n_atoms=n, max_evaluations=max_evaluations,
        )
        phono3py.forces = forces
        return forces
