# heArt — Bidirectional cardiac electrophysiology and electromechanics

A research framework based on legacy FEniCS/DOLFIN for investigating electrical activation, myocardial deformation and closed-loop hemodynamics in an idealized biventricular (BiV) heart with an explicit Purkinje (PJ) network. The project supports investigations of left bundle branch block (LBBB), regional ischemia and cardiac resynchronization therapy (CRT), including biventricular pacing (BiVP) and left bundle branch area pacing (LBBAP) configurations.

This README describes the updated December 2026 repository snapshot. It documents the implemented workflow and distinguishes configuration options from features that still require verification. It is not a validation report.

## 1. Project overview

- Three-dimensional myocardial electrophysiology using a modified FitzHugh–Nagumo-type reaction–diffusion model.
- One-dimensional Purkinje electrophysiology on a line network embedded in three-dimensional space, with branch-order-dependent diffusion.
- Bidirectional electrical coupling: Purkinje-to-myocardium excitation through terminal sites and myocardium-to-Purkinje retrograde recruitment through threshold-triggered stimulation.
- Finite-element ventricular mechanics with anisotropic passive constitutive behavior and time-varying active stress.
- Closed-loop systemic and pulmonary circulation, coupled to ventricular mechanics.
- Regional electrical conduction block, ischemic modifications and external pacing.
- Electrical activation analysis and a separate general EP protocol (`run_EP.py`); the dedicated isolated bidirectional BiV demo is not included in this snapshot.
- Mesh and fiber utilities, prepared disease markers, activation analysis, pressure–volume analysis, displacement extraction, regional strain and bullseye plots.

Here **bidirectional** specifically refers to the two electrical pathways between myocardium and Purkinje network. It does not imply a fully resolved junctional current-exchange model or establish reciprocal mechano-electric feedback.

## 2. Directory structure

```text
BiV-Ischemia-LBBB-BiVP-LBBAP-Bidirectional--main/
├── README.md
├── Singularity_dolfin2019_msucompbiomechlab  # container definition
├── fenicstools/                            # bundled Python/C++ package
│   ├── Probe.py, Interpolation.py, ...
│   ├── fem/                               # C++ sources and compiled extensions
│   ├── probe/
│   └── dofmapplotter/
├── vtk_py3/                               # empty in supplied archive
└── heArt/
    ├── README.md                          # original framework documentation
    ├── __init__.py
    ├── BiVMesh/ischemia/
    │   ├── BiV_fibers.h5
    │   ├── biv_idealized3_generalizedv11.hdf5  # mechanics
    │   └── biv_idealized3_generalizedv6.hdf5   # EP
    ├── Biv_pj_mesh_coarse/
    │   ├── pj_fiber_biv.csv
    │   └── cv/
    │       ├── pj_fiber_biv.csv
    │       ├── pj_fiber_biv.hdf5
    │       ├── PJmarked.hdf5
    │       ├── PJmarked_isch.hdf5
    │       ├── endo_LV.csv
    │       ├── 31/
    │       ├── 294/
    │       ├── 1399/
    │       └── 2800/
    ├── demo/
    │   └── BiVelectromechanics_pj_pctrl_bidirectional.py
    └── src/
        ├── ep/
        ├── mechanics/
        ├── sim_protocols/
        ├── postprocessing/
        ├── utils/
        └── bmark_analytical/
```

Numeric Purkinje subdirectories identify alternative datasets; their names alone do not establish conduction velocities or block locations. The `1399/` dataset does not contain `PJmarked_isch.hdf5` in this archive. Python caches and Git metadata are omitted. The dedicated `src/preprocessing/` directory, isolated bidirectional demo and `fch.zip` from the earlier snapshot are absent.

## 3. Software environment — Singularity and FEniCS Tools

The intended runtime is **Singularity with legacy FEniCS/DOLFIN 2019.1**, not DOLFINx. The repository contains the definition file `Singularity_dolfin2019_msucompbiomechlab` (not a built SIF image).

### 3.1 Container specification

| Component | Specification in the definition file |
|---|---|
| Base image | `quay.io/fenicsproject/stable:current` |
| Python | Python 3, with Python 3.6 library paths |
| FEniCS Tools | 2019.1, installed from the upstream release archive |
| VTK | 9.2.0, compiled with Python bindings |
| CMake | 3.13.0 |
| SUNDIALS | 3.2.1, with MPI, OpenMP, LAPACK and PETSc options |
| Gmsh | 4.12.0 |
| MPI | MPICH package; check actual runtime implementation |
| Additional packages | NumPy, SciPy, Matplotlib, pyquaternion, Boost, OpenBLAS, GSL, SWIG, compiler tools |

The source also imports `mpi4py`, `petsc4py`, `tqdm`, `vtk_py3` and FEniCS/UFL components. The base image tag `current` is mutable, so this recipe is not a fully pinned environment. Prefer the existing working SIF and record its checksum and actual package versions. No SIF or SLURM script is included.

### 3.2 FEniCS Tools

**Upstream repository:** [mikaem/fenicstools](https://github.com/mikaem/fenicstools), developed by Mikael Mortensen and Miroslav Kuchta and distributed under GNU GPL v3 or later. See the [upstream documentation](https://github.com/mikaem/fenicstools/wiki). The upstream project requires a compatible FEniCS installation; use the release specified in the Singularity definition rather than assuming the latest development branch is compatible.

The repository bundles `fenicstools/`, including Python wrappers, C++ sources and compiled `cpython-36m-x86_64-linux-gnu.so` extensions. The definition also installs FEniCS Tools 2019.1 into the container. Use one compatible installation and check which one Python imports; the bundled binaries may be incompatible with a different Python, DOLFIN, compiler or MPI ABI.

The forward Purkinje-to-myocardium coupler (`coupleEPandPJ.py`) uses `Probes` to sample Purkinje values at terminal coordinates. The updated reverse coupler (`coupleMyoandPJ_bidirectional.py`) explicitly does **not** use `fenicstools.Probes`; it constructs global vertex tables and a kernel map and assembles reverse current vectors. Other model construction and coupling modules import FEniCS Tools as well.

**Missing dependency:** `vtk_py3/` is empty in the supplied archive. Provide the compatible custom package from the original working environment or bind its parent directory into the container. An empty folder is not a usable installation; in particular, `SetBiVFiber_Quad_PyQ` and `addLVfiber_LDRB` are imported by the mesh utilities.

### 3.3 Build or reuse the container

From the repository root, on a machine that permits Singularity builds:

```bash
sudo singularity build heart-dolfin2019.sif Singularity_dolfin2019_msucompbiomechlab
```

This is an example build command; it has not been executed. On HPC, use your existing image or the site's approved build workflow. The historical recipe may require adjustments if upstream images or download locations have changed.

## 4. Quick start

### 4.1 Launch the existing container

Run the following from the outer repository root. Replace the SIF path with your actual image. The bind layout below is an example matching the demo's `/mnt/Research` imports; adjust for your host filesystem.

```bash
PROJECT="$PWD"
IMAGE=/absolute/path/to/heart-dolfin2019.sif
singularity shell --bind "$PROJECT:/mnt/Research" "$IMAGE"
```

Inside the container:

```bash
export PYTHONPATH=/mnt/Research:${PYTHONPATH:-}
cd /mnt/Research/heArt/demo
python3 -c 'import sys, dolfin, vtk, numpy, scipy, mpi4py, petsc4py; print(sys.version); print(dolfin.__version__)'
python3 -c 'import fenicstools; from fenicstools import Probes; print(fenicstools.__file__)'
python3 -c 'import vtk_py3; from vtk_py3 import SetBiVFiber_Quad_PyQ, addLVfiber_LDRB; print(vtk_py3.__file__)'
```

If the container-installed FEniCS Tools should take precedence, configure the Python search path accordingly and verify `fenicstools.__file__`. Bind any external `vtk_py3` installation as needed. The demo also appends `/mnt/Output`, `/mnt/Research/heArt` and `/home/fenicstools`; these are machine-specific paths, not required universal locations. Run from `heArt/demo/` because the mesh paths are relative to it.

### 4.2 Select simulation or postprocessing

The supplied demo currently has the simulation call commented out and `compute_activation(...)` enabled. To start a new coupled simulation, enable:

```python
run_BiV_ClosedLoop(IODet=IODetails, SimDet=SimDetails)
```

Disable `compute_activation(...)` initially if you only want to simulate. Set a new `caseID` to preserve previous results: the export helper removes existing case files and creates `Data.h5` in write mode.

From inside the container:

```bash
python3 BiVelectromechanics_pj_pctrl_bidirectional.py
# Example small MPI run (use only with a compatible MPI installation):
mpirun -np 4 python3 BiVelectromechanics_pj_pctrl_bidirectional.py
```

### 4.3 HPC execution

On a Slurm system, a possible host-side launch pattern is shown below. Use the site-approved MPI/PMI integration and an existing compatible image; the exact MSU launcher, modules, allocation and bind paths were not provided.

```bash
# From an allocated job, with PROJECT and IMAGE defined as above:
srun -n 4 singularity exec --bind "$PROJECT:/mnt/Research" "$IMAGE" \
    bash -c 'export PYTHONPATH=/mnt/Research:${PYTHONPATH:-}; cd /mnt/Research/heArt/demo; python3 BiVelectromechanics_pj_pctrl_bidirectional.py'
```

Do not nest independent MPI launchers. Verify that all ranks participate in the same communicator before scaling. Keep the SIF, mesh versions, parameter file and MPI rank count with the results. These example commands are not tested on the user's HPC system.

### 4.4 Electrical-only protocol

`heArt/src/sim_protocols/run_EP.py` provides `run_EP(IODet, SimDet)`. It is a separate EP protocol, not a drop-in replacement for the earlier dedicated bidirectional isolated runner. No standalone isolated bidirectional demo is shipped in this version.

## 5. Input configuration

The demo defines Python dictionaries directly; they do not provide a standalone CLI or JSON configuration loader.

| Dictionary | Purpose |
|---|---|
| `IODetails` | Mesh paths, case names, output directories, comparison case mappings |
| `GuccioneParams` | Passive and active mechanics parameters |
| `Circparam` | Systemic/pulmonary resistances, compliances, atrial parameters, initial volumes/flows and cycle termination |
| `SimDetails` | Time stepping, EP/PJ, disease, pacing, mechanics and circulation settings |

### 5.1 Default input/output mapping

| Key | Supplied value |
|---|---|
| `directory_me`, `directory_ep` | `../BiVMesh/ischemia/` |
| `casename_me`, `casename_me_marked` | `biv_idealized3_generalizedv11` |
| `casename_ep`, `casename_ep_marked` | `biv_idealized3_generalizedv6` |
| `directory_pj` | `../Biv_pj_mesh_coarse/cv/` |
| `casename_pj`, `casename_pj_marked` | `PJmarked_isch` |
| `pj_tnodes` (in `SimDetails`) | `pj_fiber_biv.csv` |
| `outputfolder` | `./output` |
| `folderName` | `/` |
| `caseID` | `baseline` |

Default result location: `heArt/demo/output/baseline/`. HDF5 case names refer to internal groups as well as file basenames. Do not rename a file without checking its internal group names.

### 5.2 Time and numerical parameters

| Parameter | Demo value | Interpretation |
|---|---:|---|
| `HeartBeatLength` | 800.0 | Basic cycle length (ms) |
| `dt` | 0.5 | Time increment (ms) |
| `writeStep` | 5.0 | Write every five integration steps |
| `nLoadSteps` | 25 | Initial mechanical loading steps |
| `Circparam['stop_iter']` | 0 | Terminal cycle index (counter starts at zero) |
| `Mechanics Discretization` | `P1P1` | Selected displacement/pressure discretization |
| `abs_tol`, `rel_tol` | `5e-7`, `5e-8` | Solver tolerance inputs |

Nominal field-output spacing is 2.5 ms, corresponding to approximately 320 field samples per 800 ms cycle. Check stored time coordinates and loading records rather than assuming all output files share the same sampling frequency.

### 5.3 Electrical parameters

| Parameter | Demo value | Role |
|---|---:|---|
| `isPJ` | `True` | Enable explicit Purkinje network |
| `d_pj` | 20 | Purkinje diffusion parameter |
| `branch_scaling_mode` | `bell` | Branch-order scaling mode |
| `branch_scaling` | 0.1 | Branch-order scaling parameter |
| `d_iso` | 0.005 | Myocardial isotropic diffusion parameter |
| `d_ani_factor` | 0.04 | Myocardial anisotropic diffusion parameter |
| `ani_factor` | 1000 | Sheet/sheet-normal anisotropy control |
| `PJ_current_intensity` | 6.6 | Purkinje-related stimulus parameter |
| `current_intensity` | 0.6 | Myocardial stimulus parameter |
| `ploc` | `[[0, 2.5, 1]]` | Native PJ stimulation coordinates |
| `HIS` | `[[0, 2.5, 0]]` | His reference coordinates |
| `pacing_timing` | `[[0.0, 20.0]]` | Onset and duration (ms) |

Diffusion coefficients are not measured conduction velocities. The EP excitation variable `phi` is dimensionless; stimulus parameter values should not automatically be interpreted as physical current or voltage units.

## 6. Preprocessing and input data preparation

The supplied BiV meshes and Purkinje networks are already converted and marked. This snapshot contains mesh/fiber preprocessing utilities, but not the dedicated `preprocess_PJ.py`, `markPJ.py` and `markMyo.py` scripts from the previous version. Do not invoke those missing modules using this repository alone.

### 6.1 Myocardial mesh and fiber utilities

- `heArt/src/utils/mesh_scale_create_fiberFiles.py`: `create_EDFibers(meshData)` and `create_hdf5File(...)` for fiber and mesh-file preparation; depends on the custom `vtk_py3` package.
- `heArt/src/utils/mesh_partitionMeshforEP_J.py`: mesh partitioning, segment tags and material properties, including `add_EpiSegments2hdf5`, `add_Segments2hdf5`, `partitionmeshforEP`, `defSubDomain_AHA`, `defSubDomain_Purk_3`, `defCPP_LBBB_Matprop` and `defCPP_Ischemia_Matprop`.
- `heArt/src/utils/oops_objects_MRC2.py`: mesh loading, marker handling, active-indicator construction and output management.

### 6.2 Purkinje network inputs

Use the prepared `PJmarked_isch.hdf5` and its corresponding terminal-coordinate CSV. `createPJmodel2.py` reads the mesh at the selected case group and the datasets `matid`, `branch_order` and `ischemia_mask`. All required datasets must exist even for a baseline configuration. Preserve consistency between the terminal list and the network, and check cell-marker positions visually. The original network generation/conversion workflow is not included here.

### 6.3 Disease markers

The demo records the intended ischemic sphere `[-2.29651, -0.30801, -6.58009, 3.5]` and myocardial material IDs `[0,1,2]`. These values document the intended region; editing them does not regenerate the stored masks. Likewise, `lbbb_location=2` does not automatically re-mark the Purkinje network. To change the region or block location, supply externally prepared HDF5 inputs with consistent marker, mesh, fiber and boundary data. Work on copies and verify the new fields in ParaView or using DOLFIN/HDF5 inspection before solving.

## 7. Disease and pacing scenarios

The following matrix describes intended experimental configurations, not independently validated presets. Edit the dictionaries in a copy of the demo for each run. Retain consistent mesh, material, circulation and numerical settings when comparing interventions.

| Case | `caseID` | `lbbb` | `Ischemia` | `CRT` | Pacing configuration |
|---|---|---|---|---|---|
| Baseline | `baseline` | False | False | False | Native PJ |
| LBBB | `lbbb` | True | False | False | Native PJ |
| Ischemia | `ischemia` | False | True | False | Native PJ |
| Ischemia + LBBB | `ilbbb` | True | True | False | Native PJ |
| LBBB + BiVP | `bivp` | True | False | True | Two myocardial sites |
| LBBB + LBBAP | `lbbap` | True | False | True | LBB-area site |
| Ischemia + LBBB + BiVP | `ibvp` | True | True | True | Two myocardial sites |
| Ischemia + LBBB + LBBAP | `ilbbap` | True | True | True | LBB-area site |

### 7.1 Left bundle branch block

`lbbb=True` enables the conduction modification on marked network cells. `lbbb_delay` multiplies diffusion on cells with `matid=1`: zero suppresses diffusion across those cells and a nonzero fractional value reduces it. It is not a delay in milliseconds. Changing `lbbb_location` alone does not regenerate the network marker file; prepare a new marker file externally and verify the selected cell.

### 7.2 Ischemia

`Ischemia=True` enables the prepared regional masks. The myocardial EP implementation scales diffusion in ischemic cells by `Ischemic_ep_factor` (demo: 0.01). The Purkinje EP implementation also scales its marked cells, with an internal default `Ischemic_pj_factor` of 0.1. The mechanics implementation scales passive strain energy and suppresses active stress in ischemic cells. See Section 11 for the passive-stiffness key discrepancy. Region coordinates and material IDs describe the intended preprocessing, not automatic mesh regeneration commands.

### 7.3 External pacing

The demo contains the following example coordinates in the supplied geometry's coordinate system:

```python
# BiVP: RV and LV lead sites
SimDetails['CRT_pos'] = [[1.15068, 2.28288, -5.91177],
                         [-0.49253, -3.07426, -0.85193]]
# OR LBBAP: one LBB-area site
SimDetails['CRT_pos'] = [[-0.14112, 1.99502, 0]]

SimDetails['CRT'] = True
SimDetails['CRT_pacing_timing'] = [[0.0, 20.0]]
SimDetails['CRT_current_intensity'] = 1.0
SimDetails['CRT_eps_factor'] = 1.0
```

The CRT coupler stimulates myocardial sources and applies the same timing condition and intensity to all configured sites. The LBB-area configuration can recruit the network through the reverse coupler, but is not proof of direct or selective left bundle capture. The supplied `Native_PJ_pacing` and `CRT_to_PJ` flags are not consumed by the inspected top-level source; do not assume that they switch off native stimulation or enable direct network pacing. Confirm intended native-versus-external pacing behavior in the runner and activation maps.

## 8. Bidirectional electrical coupling

```text
Native His/PJ stimulation ──────► Purkinje EP (1D)
                                       │    ▲
                       terminal sites  │    │ threshold-triggered
                                       │    │ retrograde recruitment
                                       ▼    │
External CRT stimulation ───────► Myocardial EP (3D)
                                       │
                                       ▼
                               Active contraction
                                       │
                                       ▼
                              Ventricular mechanics
                                       ↕
                          Closed-loop circulation
```

`coupleEPandPJ.py` manages forward electrical activation. `coupleMyoandPJ_bidirectional.py` evaluates a kernel-weighted myocardial excitation signal near Purkinje vertices, triggers a temporary source if the signal crosses the threshold and the vertex is not already captured, and stops the pulse upon activation or expiry. The capture state is reset at the next cycle. Reverse sources are assembled as needed rather than directly overwriting the Purkinje state variables.

| Reverse-coupling parameter | Demo value |
|---|---:|
| `Myo_to_PJ` | True |
| `Myo_PJ_apply_current` | True |
| `Myo_PJ_candidate_mode` | `all_pj_nodes` |
| `Myo_PJ_phi_threshold` | 1.1 |
| `Myo_PJ_pj_activation_threshold` | 1.1 |
| `Myo_PJ_kernel_k` | 16 |
| `Myo_PJ_current_intensity` | 1.5 |
| `Myo_PJ_stim_duration` | 2.0 |
| `Myo_PJ_total_current_cap` | 6.6 |
| `Myo_PJ_normalize_by_active_sources` | False |
| `Myo_PJ_debug` | True |
| `Myo_PJ_debug_interval` | 1.0 |

For a forward-only control, set `Myo_to_PJ=False`. Compare otherwise identical runs to isolate the effect of retrograde recruitment. Check capture locations, activation times and current diagnostics instead of treating a threshold crossing alone as physiological validation.

## 9. Source-file reference

### Electrophysiology — `src/ep/`

| File | Responsibility |
|---|---|
| `EPmodel_basic_test.py` | Myocardial EP model used by the BiV runners; anisotropic reaction–diffusion and ischemic scaling |
| `EPmodel_cpp2.py` | Purkinje EP model; stimulation, branch scaling, LBBB and ischemia |
| `EPmodel.py` | Additional EP implementation |
| `fhn.cpp` | C++ electrophysiology implementation/support source |

### Mechanics — `src/mechanics/`

| File | Responsibility |
|---|---|
| `MEmodel3_debug.py` | Mechanics class imported by the current runners; residual assembly, contraction and cavity mechanics |
| `MEmodel3.py` | Alternative mechanics implementation |
| `forms_MRC2.py` | Mechanical kinematics and variational form utilities |
| `activeforms_MRC2.py` | Active-stress forms |
| `BurkhoffTimevarying3_debug.py` | Time-varying contraction model, including atrial activation functions |
| `GuccionePas.py`, `GuccioneAct.py` | Guccione passive and active constitutive implementations |
| `holzapfelogden.py` | Holzapfel–Ogden constitutive implementation |
| `JRp.py`, `volume_ca.py` | Additional mechanics/volume-related support code |

### Simulation protocols — `src/sim_protocols/`

| File | Responsibility |
|---|---|
| `run_BiV_ClosedLoop_pctrl_bidirectional.py` | Full coupled simulation driver |
| `createEPmodel.py` | Myocardial mesh/model construction and stimulus setup |
| `createPJmodel2.py` | Purkinje mesh, marker and EP-model construction |
| `createMEmodel.py` | Mechanics construction helper |
| `coupleEPandPJ.py` | Forward PJ-to-myocardium coupling |
| `coupleMyoandPJ_bidirectional.py` | Reverse myocardium-to-PJ coupling |
| `coupleEPandCRT.py` | External myocardial stimulation |
| `coupleMEandCirc.py` | Mechanics/circulation coupling helper |
| `circ.py`, `circBiV.py` | Lumped circulation implementations |
| `run_EP.py` | Additional EP simulation protocol |
| `README.md` | Legacy protocol documentation; not all referenced scripts are present |



### Utilities — `src/utils/`

| File | Responsibility |
|---|---|
| `oops_objects_MRC2.py` | Mesh loaders, state variables, mask/indicator helpers, output management |
| `mesh_partitionMeshforEP_J.py` | Mesh segmentation and material assignment |
| `mesh_scale_create_fiberFiles.py` | Fiber and HDF5 mesh utilities |
| `edgetypebc.py` | Boundary-condition utilities |
| `nsolver.py` | Nonlinear solver wrapper |
| `snes_problem.py` | PETSc SNES problem interface |

### Postprocessing and benchmarks

| File | Responsibility |
|---|---|
| `src/postprocessing/postprocessdata2.py` | Activation, hemodynamics, displacement, strain, AHA segmentation and comparison plots |
| `src/postprocessing/postprocessdatalib2.py` | Data extraction and postprocessing support |
| `src/bmark_analytical/Holzapfel_uniaxial_stretching.py` | Analytical passive-stretch benchmark |
| `src/bmark_analytical/Time_varying.py` | Analytical time-varying model support |

## 10. Outputs and postprocessing

### 10.1 Simulation outputs

The coupled runner uses the export helper to produce the following principal results under `<outputfolder>/<caseID>/` when `folderName='/'`:

| Output | Contents |
|---|---|
| `Data.h5` | Meshes and indexed EP, PJ and mechanics fields |
| `IODet.log`, `SimDet.log` | Serialized input dictionaries |
| `SimDetRestart.log` | Updated circulatory initialization parameters (coupled run) |
| `BiV_PV.txt`, `output_PV.txt`, `output_PV.csv` | Pressure–volume records |
| `BiV_P.txt`, `BiV_Q.txt`, `BiV_V.txt` | Compartment pressures, flows and volumes |
| `BiV_log.txt`, `output_nfev.txt` | Diagnostics |
| `tpt.txt` | Written time points |
| `FHN/`, `FHN_coarse/`, other VTK outputs | Visualization fields, where written |

Key coupled HDF5 groups include `ME/mesh`, `ME/u_loading`, `ME/u`, `ME/Sactive`, `ME/t_a`, `ME/t_init`, `ME/isActive`, `ME/Eff`, `ME/fstress`, `EP/mesh`, `EP/phi`, `EP/r`, `PJ/mesh`, `PJ/phi` and `PJ/r`. 

### 10.2 Postprocessing workflow

Use the original demo dictionaries and matching `caseID` when processing results. Disable the simulation call to avoid deleting existing data. Enable the desired functions from `postprocessdata2.py`.

| Function | Purpose |
|---|---|
| `compute_activation` | Electrical activation analysis |
| `postprocessdata` | General result processing |
| `plothemodynamics`, `plotpressure` | Hemodynamic and pressure plots |
| `dumpvtk` | Export selected EP/PJ/ME fields for visualization |
| `extractdisplacementloading`, `extractdisplacement` | Recover loading and dynamic displacement fields |
| `compute_strain_fast` | Global/regional ventricular strain |
| `compute_strain_AHA_fast` | Segmented strain computation |
| `check_AHA_plot` | Inspect segmentation orientation |
| `strain_plot_AHA` | Regional strain visualization |
| `plot_PV_comparison`, `plot_PV_comparison_ind` | Pressure–volume comparison |
| `plothemodynamics_comparison`, `plothemodynamics_comparison_ind` | Hemodynamic comparison |
| `plot_strain_comparison_ind` | Strain comparison |
| `plot_AHA_time_to_systole_comparison` | Regional timing comparison |
| `bullseye_plot_terminal_nodes`, `bullseye_plot_terminal_nodes_LV14` | Regional Purkinje endpoint distributions |

Example activation export after a simulation containing EP/PJ output:

```python
compute_activation(IODet=IODetails, SimDet=SimDetails)
dumpvtk(IODet=IODetails, SimDet=SimDetails,
        EP_var=[['phi', 'CG', 1]], PJ_var=[['phi', 'CG', 1]])
```

For coupled outputs, the supplied demo includes examples of `compute_strain_fast` and `compute_strain_AHA_fast` (imported under the alias `compute_strain_AHA_mpi`). The AHA function supports reference selection, including cycle-start and maximum-volume-based end-diastolic references. The demo selects `ED_reference='cycle_start'`, `LVid=[0,1]`, `RVid=2`, `PV_LV_col=2`, `n_loading_rows=25` and `R_apex=1.0`. Verify these against the actual mesh and output before using the strain results. AHA segmentation and RV segmentation functions are available; verify anatomical orientation and selected reference frame before comparing cases.

Case comparisons use `IODetails` directory mappings and `comparison_plot_mode` (`disease`, `pacing`, `ischemic_pacing`). Check manually constructed paths: some commented example expressions concatenate the output directory and case name without a separator; use `os.path.join` instead. Replace the hard-coded comparison plot destination with a writable local path. The example label `ibivp` also differs from the directory mapping `ibvp`.

## 11. Important implementation checks for this snapshot

1. **BiV active-region handling:** the earlier region-0 exception is no longer present in the inspected active-stress loop. The current mapping `{3: 0.2, 4: 0.1}.get(r, 1.0)` allows `[0,1,2]` to receive ventricular active stress. The base is separately tagged by `annulus_region=[3]`. This is a static inspection finding, not evidence of successful mechanics convergence.
2. **Ischemic stiffness spelling:** the demo sets `Ischemic_stiffness_factor=3.0`, while the BiV residual reads `ischemic_stiffness_factor`, defaulting to 2.0. Reconcile before conducting stiffness sensitivity studies.
3. **Purkinje ischemia scaling:** `EPmodel_cpp2.py` reads `Ischemic_pj_factor`, but `createPJmodel2.py` does not explicitly forward it. Verify the intended factor reaches the model instead of its internal default of 0.1.
4. **Pacing switches:** `Native_PJ_pacing` and `CRT_to_PJ` are defined in the demo but are not read by the inspected source. Confirm native stimulation and capture behavior using activation maps.
5. **Dependency and ABI compatibility:** `vtk_py3/` is empty; provide the original package. Confirm that imported FEniCS Tools and its compiled extensions match the runtime. Record actual Python, DOLFIN, PETSc and MPI versions.
6. **Output safety:** use unique case identifiers, because simulation initialization clears the existing case files.
7. **Preprocessing completeness:** the prepared masks are included; the dedicated scripts for generating new masks and converting Purkinje networks are not. Restore those tools separately if changing geometry or pathology locations.
8. **Parallel reproducibility:** check serial and small-rank runs, forward and reverse capture, global vector assembly and solver convergence before increasing rank count. The reverse coupling implementation explicitly avoids FEniCS Tools Probes, but the forward pathway still uses them.

## 12. Suggested verification sequence

1. Check container imports, mesh marker consistency, and LV/septum/RV/annulus IDs.
2. Inspect baseline Purkinje and ventricular activation times and maps.
3. Compare forward-only and bidirectional runs with identical settings.
4. Check LBBB and ischemia masks and resulting electrical activation.
5. Test BiVP and LBB-area pacing with local and global activation maps and retrograde capture diagnostics.
6. Assess baseline coupled pressures, volumes, ejection fractions and cycle convergence.
7. Compare matched disease and pacing cases using pump function, regional strain and mechanical timing.
8. Archive configurations, mesh identifiers, software versions, container checksum, launch command and MPI rank count with results.

## 13. Scope and attribution

The original `heArt` README describes a FEniCS-based cardiac simulator. This updated README focuses on the supplied bidirectional BiV/CRT implementation. It does not replace the original simulation code or change any model parameters. The archive supplies a Singularity definition but not a complete dependency lockfile, license, citation metadata or validated reference dataset; obtain these from the project maintainers before external distribution or publication.
