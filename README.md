<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" alt="LAMMPS-ESP" width="520">
  </picture>
</p>

<h1 align="center">Fast Ewald summation with prolates for LAMMPS</h1>

<p align="center">
  <a href="#performance">Performance</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#settings">Settings</a> &nbsp;·&nbsp;
  <a href="#benchmark-systems-and-data">Benchmark data</a> &nbsp;·&nbsp;
  <a href="#citing">Citing</a>
</p>

LAMMPS-ESP is a fork of [LAMMPS](https://github.com/lammps/lammps) with a fast solver for long-range Coulomb interactions in molecular dynamics (MD) simulations. The solver uses Ewald summation with prolates (ESP). This method uses prolate spheroidal wave functions (PSWFs) to split the interactions between direct space and a Fourier mesh and to spread the charges onto the mesh. At equal cutoff and force accuracy, its mesh is much coarser than that of the particle-particle particle-mesh method (PPPM) of LAMMPS. For 21,624 atoms of water at a cutoff of 9&nbsp;Å and a relative force error of about 10⁻⁴, PPPM uses 60³ mesh points and ESP uses 25³.

- **Performance.** In LAMMPS, a full MD step for water with 3.6 and 106&nbsp;million atoms is 3–7× faster with ESP than with PPPM. In GROMACS, a full MD step for systems with one million atoms or more is 2.5–6× faster with ESP than with particle mesh Ewald (PME).
- **Accuracy.** The solver takes the target relative force error as its argument and selects the mesh. In the [water example](#mesh-size-at-equal-accuracy) the measured errors are below the targets from 10⁻⁴ to 10⁻⁶.
- **Interface.** ESP is a `kspace_style` with two matching pair styles. The other parts of a LAMMPS input script stay the same.
- **Data.** This repository contains the input files of the LAMMPS and GROMACS benchmarks. The GROMACS solver has [its own repository](#related-software).

## Performance

<p align="center">
  <img src="docs/images/systems.png" alt="Three systems from this repository: SPC/E water with 21,624 atoms, lysozyme in water with 1,036,152 atoms and a LiTFSI electrolyte with 1,011,392 atoms" width="100%">
</p>

### Published timings

The table gives the speedup of a full MD step on CPUs, as reported in the [paper](#citing). A step includes all forces, neighbor lists, constraints and the thermostat. The Coulomb cutoff is 0.9&nbsp;nm for all methods. The order is the number of mesh points per dimension that each charge is spread to.

<table>
  <thead>
    <tr><th rowspan="2" align="left">Code</th><th rowspan="2" align="left">System</th><th rowspan="2" align="right">CPU cores</th><th rowspan="2" align="right">Relative<br>force error</th><th colspan="2">Mesh spacing (nm)</th><th colspan="2">Order</th><th rowspan="2" align="right">Speedup</th></tr>
    <tr><th align="right">PPPM<br>or PME</th><th align="right">ESP</th><th align="right">PPPM<br>or PME</th><th align="right">ESP</th></tr>
  </thead>
  <tbody>
    <tr><td>LAMMPS</td><td>Water, 3.6 and 106&nbsp;million&nbsp;atoms</td><td align="right">12&nbsp;to&nbsp;9,000</td><td align="right">10⁻⁴</td><td align="right">0.10</td><td align="right">0.26</td><td align="right">5</td><td align="right">5</td><td align="right"><b>3–7×</b></td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="3">GROMACS</td><td>Water, 4.2 and 192&nbsp;million&nbsp;atoms</td><td align="right">12&nbsp;to&nbsp;9,000</td><td align="right">10⁻⁵</td><td align="right">0.046</td><td align="right">0.19</td><td align="right">5</td><td align="right">8</td><td align="right"><b>5–6×</b></td></tr>
    <tr><td>Lysozyme in water, 1,036,152&nbsp;atoms</td><td align="right">960</td><td align="right">2&nbsp;×&nbsp;10⁻⁴</td><td align="right">0.12</td><td align="right">0.25</td><td align="right">5</td><td align="right">5</td><td align="right"><b>2.5×</b></td></tr>
    <tr><td>LiTFSI electrolyte, 1,011,392&nbsp;atoms</td><td align="right">960</td><td align="right">10⁻⁵</td><td align="right">0.049</td><td align="right">0.194</td><td align="right">5</td><td align="right">8</td><td align="right"><b>5×</b></td></tr>
  </tbody>
</table>

The speedup in LAMMPS increases with the number of cores. Above 1,000 cores it is 5–7×.

<details>
<summary><b>Coulomb-only timings in GROMACS</b></summary>

<br>

In these runs the Lennard-Jones interactions were disabled and only the time of the Coulomb interactions was compared. The cutoff of ESP was reduced to balance the direct-space part and the mesh part.

<table>
  <thead>
    <tr><th rowspan="2" align="left">System</th><th rowspan="2" align="right">CPU cores</th><th rowspan="2" align="right">Relative<br>force error</th><th colspan="2">Cutoff (nm)</th><th colspan="2">Mesh spacing (nm)</th><th rowspan="2" align="right">Speedup of the<br>Coulomb part</th></tr>
    <tr><th align="right">PME</th><th align="right">ESP</th><th align="right">PME</th><th align="right">ESP</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="2">Water, 375 to 12&nbsp;million&nbsp;atoms</td><td align="right">1</td><td align="right">10⁻³</td><td align="right">1.0</td><td align="right">0.5</td><td align="right">0.13</td><td align="right">0.14</td><td align="right"><b>3.2×</b></td></tr>
    <tr><td align="right">1</td><td align="right">10⁻⁴</td><td align="right">1.0</td><td align="right">0.5</td><td align="right">0.083</td><td align="right">0.10</td><td align="right"><b>3.3×</b></td></tr>
    <tr><td>Membrane protein, 81,743&nbsp;atoms</td><td align="right">12&nbsp;to&nbsp;384</td><td align="right">4&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.0</td><td align="right">0.7</td><td align="right">0.12</td><td align="right">0.20</td><td align="right"><b>2.6×</b></td></tr>
    <tr><td>Ribosome, 2&nbsp;million&nbsp;atoms</td><td align="right">96&nbsp;to&nbsp;3,000</td><td align="right">10⁻³</td><td align="right">1.0</td><td align="right">0.6</td><td align="right">0.135</td><td align="right">0.16</td><td align="right"><b>3×</b></td></tr>
    <tr><td>Concanavalin A, 62,045&nbsp;atoms,<br>truncated octahedron</td><td align="right">1&nbsp;to&nbsp;96</td><td align="right">4&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.2</td><td align="right">0.5</td><td align="right">0.12</td><td align="right">0.12</td><td align="right"><b>4.1×</b></td></tr>
    <tr><td>RNA, 1,232,355&nbsp;atoms,<br>rhombic dodecahedron</td><td align="right">12&nbsp;to&nbsp;768</td><td align="right">2&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.0</td><td align="right">0.7</td><td align="right">0.09</td><td align="right">0.16</td><td align="right"><b>4×</b></td></tr>
  </tbody>
</table>

</details>

<details>
<summary><b>Hardware, versions and settings</b></summary>

<br>

- **Hardware.** Each node has two AMD EPYC 9474F processors with 48 cores each. The nodes are connected by HDR-200 InfiniBand.
- **Versions.** The timings used ESP in LAMMPS 19&nbsp;Nov&nbsp;2024 and in GROMACS 2025.1. The LAMMPS source in this repository has since been updated to version 30&nbsp;Mar&nbsp;2026.
- **PPPM and PME.** Both used their default order and cutoff. The mesh spacing was reduced until the measured error reached the listed value.
- **Force error.** The relative root-mean-square (RMS) force error is the RMS deviation from a reference divided by the RMS force of the reference. Both are taken over all atoms.

</details>

### Mesh size at equal accuracy

The table compares ESP and PPPM in this repository for the water box in [`LAMMPS-Water`](LAMMPS-Water). The settings in each row give similar measured force errors. The box is replicated to 21,624 atoms and the cutoff is 9&nbsp;Å.

<table>
  <thead>
    <tr><th colspan="3">ESP</th><th colspan="3">PPPM</th><th rowspan="2" align="right">Ratio of<br>mesh points</th></tr>
    <tr><th align="left">Setting</th><th align="right">Mesh</th><th align="right">Measured<br>force error</th><th align="left">Setting</th><th align="right">Mesh</th><th align="right">Measured<br>force error</th></tr>
  </thead>
  <tbody>
    <tr><td><code>esp 1.0e-3</code>, order 5</td><td align="right">20³</td><td align="right">6.2&nbsp;×&nbsp;10⁻⁴</td><td><code>pppm 1.0e-4</code></td><td align="right">36³</td><td align="right">7.1&nbsp;×&nbsp;10⁻⁴</td><td align="right"><b>5.8</b></td></tr>
    <tr><td><code>esp 1.0e-4</code></td><td align="right">25³</td><td align="right">9.4&nbsp;×&nbsp;10⁻⁵</td><td><code>pppm 1.0e-5</code></td><td align="right">60³</td><td align="right">8.2&nbsp;×&nbsp;10⁻⁵</td><td align="right"><b>14</b></td></tr>
    <tr><td><code>esp 1.0e-5</code></td><td align="right">30³</td><td align="right">7.4&nbsp;×&nbsp;10⁻⁶</td><td><code>pppm 1.0e-6</code></td><td align="right">96³</td><td align="right">9.4&nbsp;×&nbsp;10⁻⁶</td><td align="right"><b>33</b></td></tr>
  </tbody>
</table>

**The accuracy arguments of `esp` and `pppm` are not equivalent.** LAMMPS defines the argument of `pppm` relative to the force between two unit charges at a distance of 1&nbsp;Å. The argument of `esp` is the target error relative to the RMS force. In this example `pppm` needs an argument ten times smaller than `esp` for a similar error.

The errors are relative RMS errors of the Coulomb forces for one configuration. The reference is an Ewald sum with an accuracy setting of 10⁻⁹. It agrees with a second Ewald sum at a cutoff of 12&nbsp;Å to a relative error of 10⁻⁶. PPPM used its default order of 5. The order of ESP was set explicitly in the first row only. LAMMPS selected all meshes automatically.

## Quick start

### Build

ESP is part of the `KSPACE` package. The water example also needs `MOLECULE` and `RIGID`. The build requires CMake and a C++17 compiler. An MPI library is needed for parallel runs.

```bash
git clone --depth 1 https://github.com/LiangJiuyang/Ewald-Splitting-with-Prolates.git
cd Ewald-Splitting-with-Prolates
cmake -S LAMMPS/cmake -B build \
  -D CMAKE_BUILD_TYPE=Release \
  -D PKG_KSPACE=on \
  -D PKG_MOLECULE=on \
  -D PKG_RIGID=on \
  -D FFT_FFTW_THREADS=off
cmake --build build -j 4
```

The option `FFT_FFTW_THREADS=off` disables threads in the FFTW3 library. In our tests with threaded FFTW3, runs with `esp` or `pppm` could crash on exit after the simulation had finished. The [LAMMPS manual](https://docs.lammps.org/Build.html) describes the other build options.

### Run the water example

Save this script as `in.esp` in the folder `LAMMPS-Water`. It simulates 21,624 atoms of SPC/E water.

```lammps
units           real
atom_style      full
bond_style      harmonic
angle_style     harmonic
pair_style      lj/cut/coul/esp 9.0
kspace_style    esp 1.0e-4

read_data       equi_bulk.4000000.data
replicate       2 2 2

pair_coeff      1 1 0.1556 3.166
pair_coeff      * 2 0.0 0.0
bond_coeff      1 1000.0 1.0
angle_coeff     1 100.0 109.47
special_bonds   lj/coul 0.0 0.0 0.5

fix             1 all shake 1.0e-4 100 0 b 1 a 1
fix             2 all nvt temp 298.0 298.0 100.0
timestep        1.0
thermo          50
run             200
```

```bash
cd LAMMPS-Water
../build/lmp -in in.esp
```

For a parallel run, use `mpirun -np 8 ../build/lmp -in in.esp`. The output lists the parameters that ESP selected. For this example they include `grid = 25 25 25` and `stencil order = 6`.

The script [`in.spce-bulk-nvt`](LAMMPS-Water/in.spce-bulk-nvt) in the same folder computes reference forces with a standard Ewald sum. It does not use ESP by default.

### Convert an existing input script

Replace the pair style and the k-space style. The coefficients in `pair_coeff` stay the same.

```lammps
# PPPM
pair_style    lj/cut/coul/long 9.0
kspace_style  pppm 1.0e-5

# ESP
pair_style    lj/cut/coul/esp 9.0
kspace_style  esp 1.0e-4
```

Verify the forces of a new system against a converged Ewald sum before production runs.

⭐ **Found ESP useful?** A GitHub star helps other researchers discover our work and lets us know it has been helpful to you.

## Settings

| Command | Meaning |
|:---|:---|
| `kspace_style esp ACCURACY` | Selects ESP. `ACCURACY` is the target relative force error. It determines the mesh and the order. |
| `kspace_style esp ACCURACY SPREADING` | Also sets the tolerance of the spreading window. The default is half of `ACCURACY`. |
| `pair_style lj/cut/coul/esp LJ_CUTOFF [COUL_CUTOFF]` | Lennard-Jones and direct-space Coulomb interactions. The second cutoff is optional. |
| `pair_style coul/esp CUTOFF` | Direct-space Coulomb interactions only. |
| `kspace_modify mesh NX NY NZ` | Sets the mesh. Each number is increased to the next product of 2, 3 and 5. |
| `kspace_modify order P` | Sets the order. |
| `kspace_modify diff ad` or `diff ik` | Computes the mesh forces by analytic differentiation (default) or in Fourier space. |

Place `kspace_modify` after `kspace_style`. The LAMMPS documentation in this repository describes the [k-space style](LAMMPS/doc/src/kspace_style.rst) and the [pair styles](LAMMPS/doc/src/pair_lj_cut_coul.rst).

The default order depends on the accuracy:

| `ACCURACY` | 10⁻³ | 5&nbsp;×&nbsp;10⁻⁴ | 10⁻⁴ | 5&nbsp;×&nbsp;10⁻⁵ | 10⁻⁵ | 10⁻⁶ |
|:---|---:|---:|---:|---:|---:|---:|
| Default order | 4 | 5 | 6 | 7 | 8 | 10 |

At an accuracy of 10⁻³ we recommend `kspace_modify order 5`. In the water example this reduces the force error from 2.7&nbsp;×&nbsp;10⁻³ to 6.2&nbsp;×&nbsp;10⁻⁴ on the same mesh.

### Limitations

- **Pair styles.** ESP works with `coul/esp` and `lj/cut/coul/esp`. There are no ESP versions of the CHARMM, TIP4P or long-range dispersion styles.
- **Triclinic cells.** Add `kspace_modify diff ik`. The default `diff ad` does not support triclinic cells and stops with an error.
- **Boundaries.** The cell must be periodic in all three dimensions. For slab systems, use `kspace_modify slab`.
- **Hardware.** ESP runs on CPUs with MPI. There are no versions for the GPU, KOKKOS, INTEL and OPENMP packages.

## How ESP works

Ewald methods split the Coulomb interaction at a cutoff $r_c$ into a smooth long-range part and a short-range part:

```math
\frac{1}{r} = \frac{1}{r}\int_0^{r/r_c}\chi(x)\,dx + \frac{1}{r}\left(1-\int_0^{r/r_c}\chi(x)\,dx\right).
```

The first term is computed on a mesh with fast Fourier transforms (FFTs). The second term is summed directly over pairs within the cutoff. ESP changes this scheme in two places.

1. **Splitting.** PME and PPPM use a Gaussian for $\chi$. ESP uses the PSWF $\psi_0^c$, normalized so that its integral from 0 to 1 is one. For a given cutoff and error, this function needs the smallest range of Fourier modes. The short-range part is exactly zero at the cutoff. The parameter $c$ follows from the target error, and the mesh spacing is $h = \pi r_c / c$. For errors of 10⁻³, 10⁻⁴ and 10⁻⁵, $c$ is 9.54, 12.02 and 14.47. In the limit of small errors, the mesh has half as many points along each axis as with a Gaussian.
2. **Spreading.** PME and PPPM use B-splines to spread the charges onto the mesh and to interpolate the forces. ESP uses a second PSWF. At their default order of 5, B-splines require a mesh that is finer than the splitting alone would need. ESP reaches the target error on the coarse mesh.

The smaller mesh shortens the FFTs and reduces the communication between processes. The paper gives the derivation and the choice of the parameters.

## Benchmark systems and data

| Folder | Content |
|:---|:---|
| [`LAMMPS`](LAMMPS) | LAMMPS source code. The ESP solver and its pair styles are in [`src/KSPACE`](LAMMPS/src/KSPACE). |
| [`LAMMPS-Water`](LAMMPS-Water) | Equilibrated SPC/E water with 2,703 atoms and a script for reference forces |
| [`LysoProtein`](LysoProtein) | GROMACS input for 27 lysozyme molecules in water, 1,036,152 atoms |
| [`Li-ion-Electrolyte`](Li-ion-Electrolyte) | GROMACS input for an aqueous LiTFSI electrolyte, 1,011,392 atoms |
| [`Transmembrane`](Transmembrane) | GROMACS input for the bovine bc1 complex in a lipid membrane, 809,997 atoms. The files are from [MemProtMD](https://memprotmd.bioch.ox.ac.uk/_ref/mpstruc/transmembrane-proteins-alpha-helical/_sim/1sqq_default_dppc/Chain.D/) with small changes for current GROMACS versions. |
| [`gromacs_bench`](gromacs_bench) | GROMACS input and scripts for the timings and force errors in the paper, including the triclinic systems |
| [`error_bench`](error_bench/README.md) | Scripts and data for an analysis of the ESP force error, with a patch for upstream LAMMPS |

The GROMACS files are for [GROMACS-ESP](#related-software). It uses the same `.mdp` options as PME, including `coulombtype = pme`. The option `ewald_rtol` sets the target force error. Some large configurations are not part of this repository. The files named `download_link.txt` give their location.

The code and data of the paper are archived on Zenodo: [code](https://doi.org/10.5281/zenodo.19547608) and [data](https://doi.org/10.5281/zenodo.19559644).

## Related software

| Repository | Content |
|:---|:---|
| [GROMACS-ESP](https://github.com/lu1and10/Ewald-Splitting-with-Prolates) | ESP for GROMACS |
| [OpenMM-ESP](https://github.com/LiangJiuyang/OpenMM-ESP) | ESP for OpenMM on GPUs, including the polarizable force fields AMOEBA and HIPPO |

## Citing

If you use LAMMPS-ESP, please cite the following paper and state the Git commit that you used.

Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating molecular dynamics simulations using fast Ewald summation with prolates*. Nature Communications **17**, 6681 (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)

<details>
<summary><b>BibTeX</b></summary>

<br>

```bibtex
@article{Liang2026ESP,
  author  = {Liang, Jiuyang and Lu, Libin and Barnett, Alex and
             Greengard, Leslie and Jiang, Shidong},
  title   = {Accelerating molecular dynamics simulations using fast
             {Ewald} summation with prolates},
  journal = {Nature Communications},
  volume  = {17},
  pages   = {6681},
  year    = {2026},
  doi     = {10.1038/s41467-026-73232-8}
}
```

</details>

An earlier version is available as a preprint, [arXiv:2505.09727](https://arxiv.org/abs/2505.09727). Please cite the published article. To cite LAMMPS itself, see [`LAMMPS/CITATION.cff`](LAMMPS/CITATION.cff).

### Related publications

<details>
<summary><b>Other papers on ESP and related methods</b></summary>

<br>

**ESP theory and extensions**

- **Constant pressure (NPT).** Jiuyang Liang, Libin Lu and Shidong Jiang. *Fast Ewald summation with prolates for charged systems in the NPT ensemble*. Journal of Computational Physics **566**, 115286 (2026). [doi:10.1016/j.jcp.2026.115286](https://doi.org/10.1016/j.jcp.2026.115286), [arXiv:2601.00161](https://arxiv.org/abs/2601.00161)
- **Error analysis and parameter selection.** Jiuyang Liang. *Accurate error estimation and parameter selection for Ewald summation with prolates*. Journal of Chemical Theory and Computation (2026). [doi:10.1021/acs.jctc.6c01764](https://doi.org/10.1021/acs.jctc.6c01764)
- **Machine learning potentials.** Jiuyang Liang, Libin Lu, Yajie Ji and Shidong Jiang. *Prolate spheroidal wave functions enable fast and exponent-aware long-range machine learning interatomic potentials*. [arXiv:2606.06617](https://arxiv.org/abs/2606.06617) (2026).
- **Kernel design.** Shidong Jiang, Jiuyang Liang and Libin Lu. *Kernel design in particle mesh Ewald methods: splitting, interpolation, and upsampling*. [arXiv:2611.23737](https://arxiv.org/abs/2611.23737) (2026).

**ESP in other software**

- **GPU molecular dynamics.** Gianni De Fabritiis and Stefan Doerr. *AI agents write the fastest GPU molecular dynamics engine*. [arXiv:2612.15283](https://arxiv.org/abs/2612.15283) (2026). The engine uses ESP for large boxes.

**Related methods that split the kernel with prolates**

- **Dual-space multilevel kernel splitting (DMK).** Shidong Jiang and Leslie Greengard. *A dual-space multilevel kernel-splitting framework for discrete and continuous convolution*. Communications on Pure and Applied Mathematics **78**, 1086–1143 (2025). [doi:10.1002/cpa.22240](https://doi.org/10.1002/cpa.22240), [arXiv:2308.00292](https://arxiv.org/abs/2308.00292)
- **Stokes flow.** Ludvig af Klinteberg, Leslie Greengard, Shidong Jiang and Anna-Karin Tornberg. *Fast summation of Stokes potentials using a new kernel-splitting in the DMK framework*. Journal of Computational Physics **559**, 114892 (2026). [doi:10.1016/j.jcp.2026.114892](https://doi.org/10.1016/j.jcp.2026.114892), [arXiv:2509.21471](https://arxiv.org/abs/2509.21471)
- **Monte Carlo.** Xuanzhao Gao, Shidong Jiang, Jiuyang Liang and Qi Zhou. *An O(log N) Monte Carlo method for periodic Coulomb systems*. SIAM Journal on Scientific Computing **48**, A3182–A3207 (2026). [doi:10.1137/26m1841938](https://doi.org/10.1137/26m1841938), [arXiv:2601.09288](https://arxiv.org/abs/2601.09288)
- **Mathematical analysis.** Erik Boström, Anna-Karin Tornberg and Ludvig af Klinteberg. *Fast Ewald summation using prolate spheroidal wave functions*. [arXiv:2602.16591](https://arxiv.org/abs/2602.16591) (2026).
- **Rectangular cells with any periodicity.** David Krantz, Ludvig af Klinteberg and Anna-Karin Tornberg. *Fast summation on rectangular cuboids with arbitrary periodicity in the DMK framework*. [arXiv:2606.27134](https://arxiv.org/abs/2606.27134) (2026).
- **Triclinic cells.** Xuanzhao Gao, Leslie Greengard and Shidong Jiang. *An adaptive fast algorithm for periodic Coulomb lattice sums in arbitrary unit cells*. [arXiv:2606.28608](https://arxiv.org/abs/2606.28608) (2026).
- **Brinkman flow.** Erik Boström and Ludvig af Klinteberg. *Accelerating Brinkman flow computations using dual-space kernel splitting*. [arXiv:2612.19989](https://arxiv.org/abs/2612.19989) (2026).

Last updated in December 2026. If a paper is missing, please open an issue.

</details>

### ESP around the world

<p align="center">
  <a href="https://liangjiuyang.github.io/Ewald-Splitting-with-Prolates/globe/"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/citation-globe.png">
    <img src="docs/images/citation-globe.webp" alt="A turning globe with water molecules above the countries and regions where ESP has found its way into research" width="75%">
  </picture></a>
</p>

ESP is open source, shared to lend a hand to any research that needs it. The [interactive map](https://liangjiuyang.github.io/Ewald-Splitting-with-Prolates/globe/) shows the 14 countries and regions where it has found its way into research. The locations are the author affiliations of 22 works that cite the ESP paper ([OpenAlex](https://openalex.org), 25 December 2026).

## Developers

LAMMPS-ESP is developed at the Flatiron Institute, Simons Foundation, by Jiuyang Liang (lead developer), Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. It is not an official release of LAMMPS.

## License

LAMMPS-ESP is distributed under the [GNU General Public License, version 2](LICENSE.txt), like LAMMPS.

<!--
<a href="https://info.flagcounter.com/pz9h"><img src="https://s01.flagcounter.com/count2/pz9h/bg_FFFFFF/txt_000000/border_CCCCCC/columns_4/maxflags_12/viewers_0/labels_0/pageviews_0/flags_0/percent_0/" alt="Flag Counter" border="0"></a>
-->
