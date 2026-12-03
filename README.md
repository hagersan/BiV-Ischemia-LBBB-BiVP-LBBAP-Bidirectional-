# heArt — Bidirectional cardiac electrophysiology and electromechanics

A research framework based on legacy FEniCS/DOLFIN for investigating electrical activation, myocardial deformation and closed-loop hemodynamics in an idealized biventricular (BiV) heart with an explicit Purkinje (PJ) network. The project supports investigations of left bundle branch block (LBBB), regional ischemia and cardiac resynchronization therapy (CRT), including biventricular pacing (BiVP) and left bundle branch area pacing (LBBAP) configurations.

This README describes the supplied December 2026 project snapshot. It documents the implemented workflow and distinguishes configuration options from features that still require verification. It is not a validation report.

## 1. Project overview

- Three-dimensional myocardial electrophysiology using a modified FitzHugh–Nagumo-type reaction–diffusion model.
- One-dimensional Purkinje electrophysiology on a line network embedded in three-dimensional space, with branch-order-dependent diffusion.
- Bidirectional electrical coupling: Purkinje-to-myocardium excitation through terminal sites and myocardium-to-Purkinje retrograde recruitment through threshold-triggered stimulation.
- Finite-element ventricular mechanics with anisotropic passive constitutive behavior and time-varying active stress.
- Closed-loop systemic and pulmonary circulation, coupled to ventricular mechanics.
- Regional electrical conduction block, ischemic modifications and external pacing.
- Isolated EP simulations for electrical calibration before coupled electromechanical simulations.
- Mesh preprocessing, activation analysis, pressure–volume analysis, displacement extraction, regional strain and bullseye plots.

Here **bidirectional** specifically refers to the two electrical pathways between myocardium and Purkinje network. It does not imply a fully resolved junctional current-exchange model or establish reciprocal mechano-electric feedback.

## 2. Directory structure

```text
heArt/
├── README.md
├── __init__.py
├── BiVMesh/
│   └── ischemia/
│       ├── BiV_fibers.h5
│       ├── biv_idealized3_generalizedv11.hdf5   # mechanics mesh
│       └── biv_idealized3_generalizedv6.hdf5    # EP mesh
├── Biv_pj_mesh_coarse/
│   ├── pj_fiber_biv.csv
│   └── cv/
│       ├── pj_fiber_biv.csv                    # terminal coordinates
│       ├── pj_fiber_biv.hdf5                   # network mesh
│       ├── PJmarked.hdf5                      # marked network
│       ├── PJmarked_isch.hdf5                 # network with ischemia mask
│       ├── endo_LV.csv
│       ├── 31/                                # alternate network datasets
│       ├── 294/
│       ├── 1399/
│       └── 2800/
├── demo/
│   ├── BiVelectromechanics_pj_pctrl_bidirectional.py
│   └── BiVelectromechanics_pj_pctrl_bidirectional_isolated.py
├── src/
│   ├── ep/
│   ├── mechanics/
│   ├── preprocessing/
│   ├── sim_protocols/
│   ├── postprocessing/
│   ├── utils/
│   └── bmark_analytical/
└── fch.zip                                    # supplementary full-heart archive
```

Python package initializers, Git metadata and generated `__pycache__` directories are omitted from this overview. The numeric Purkinje subdirectories are alternative supplied data sets; their names alone do not establish conduction velocities or anatomical block locations. `fch.zip` contains additional `FCHMesh/`, `FCH_pj_mesh/` and source files; it is not needed for the default idealized BiV demo and is not covered by the BiV run instructions below.

## 3. Software environment

Use an existing compatible **legacy FEniCS/DOLFIN** environment, preferably the same container used to generate the original results. This is not a DOLFINx project.

Required imports identified in the source include Python, DOLFIN/FEniCS, UFL/FFC, NumPy, SciPy, MPI (`mpi4py`), PETSc (`petsc4py`), VTK, Matplotlib, `tqdm`, `fenicstools` and the custom `vtk_py3` package. Native compiler and MPI-enabled HDF5 support are also relevant to the compiled expressions and parallel mesh I/O.

The archive contains Python 3.6 bytecode caches, but no complete environment specification, container definition or SLURM submission script. Exact compatible versions must be obtained from the original working environment. In particular, `vtk_py3` and `fenicstools` are external dependencies, not packages bundled at the top level of this archive. The previous README referenced a Singularity build file and demonstration scripts that are absent here.

Example import check, from the extracted project root with its parent on `PYTHONPATH`:

```bash
export PYTHONPATH="$(dirname "$PWD"):${PYTHONPATH:-}"
python -c 'import dolfin, vtk, vtk_py3, fenicstools, numpy, scipy, mpi4py, petsc4py, matplotlib, tqdm; print(dolfin.__version__)'
```

## 4. Quick start

### 4.1 Extract and configure

```bash
unzip heArt.zip
cd heArt
export PYTHONPATH="$(dirname "$PWD"):${PYTHONPATH:-}"
cd demo
mkdir -p output/baseline
```

Run from `demo/` because the supplied input mesh paths are relative to that directory. Both demos also append machine-specific paths (`/mnt/Research`, `/mnt/Output`, `/mnt/Research/heArt`, `/home/fenicstools`) to `sys.path`. Adjust these for your installation. Ensure the selected case output directory exists and is writable.

**Important:** the export helper deletes existing files in the target case directory and opens `Data.h5` in write mode. Use a new `caseID` for every run you want to preserve; do not reuse the same baseline output directory for isolated and coupled runs.

### 4.2 Isolated EP simulation

```bash
python BiVelectromechanics_pj_pctrl_bidirectional_isolated.py
```

This demo has its simulation call enabled. Its runner initializes EP and PJ and advances electrical activation without the full mechanical/hemodynamic time integration. Use it to check baseline activation, conduction block and pacing recruitment before launching an expensive coupled simulation.

### 4.3 Coupled electromechanics

In `BiVelectromechanics_pj_pctrl_bidirectional.py`, uncomment:

```python
run_BiV_ClosedLoop(IODet=IODetails, SimDet=SimDetails)
```

Initially comment out `compute_activation(...)` if only running the simulation. In the supplied snapshot, the simulation call is commented and `compute_activation(...)` is enabled; running the file unchanged attempts postprocessing, not a new coupled run.

Before a coupled BiV run, resolve the active-region mismatch described in Section 11. Then launch:

```bash
python BiVelectromechanics_pj_pctrl_bidirectional.py
# Example MPI launch, using the launcher matching the installed MPI library:
mpirun -np 4 python BiVelectromechanics_pj_pctrl_bidirectional.py
```

These are example launch commands, not tested installation or execution commands. On HPC, use the site-approved MPI/container launcher and validate a short run before increasing resources.

## 5. Input configuration

Both demos define Python dictionaries directly; they do not provide a standalone CLI or JSON configuration loader.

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

Default result location: `demo/output/baseline/`. HDF5 case names refer to internal groups as well as file basenames. Do not rename a file without checking its internal group names.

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

## 6. Preprocessing

The default meshes are already supplied in HDF5 form. Preprocessing is needed when changing geometry, conduction networks, block location or ischemic regions. Back up all inputs before modifying them.

### 6.1 Purkinje conversion

`src/preprocessing/preprocess_PJ.py` exposes `preprocess_PJ(PJ_meshfilename, PJ_meshoutfilename)`.

- Input: VTK XML unstructured grid (`.vtu`) containing two-node line cells and a cell-data array named `strahler_order`.
- Converts the network to a DOLFIN interval mesh (topological dimension 1, geometric dimension 3).
- Writes `<output>.hdf5`, including `<case>/branch_order`.
- Identifies vertices incident to one cell and writes their coordinates to `<output>.csv`. Inspect these endpoints to distinguish actual junctions from the proximal/root endpoint.

Example in a separate preprocessing working directory, with an appropriate VTU input and the package on `PYTHONPATH`:

```python
from heArt.src.preprocessing.preprocess_PJ import preprocess_PJ
preprocess_PJ('network.vtu', 'pj_fiber_biv')
```

The top-level BiV data contain converted meshes, not the original network VTU or fractal-tree generation code. The nested full-heart archive contains a separate network VTU.

### 6.2 Mark the conduction block

`src/preprocessing/markPJ.py` exposes `markPJ_cells(IODet, SimDet)`.

```python
from heArt.src.preprocessing.markPJ import markPJ_cells
markPJ_cells(
    {'directory_pj': '.', 'casename_pj': 'pj_fiber_biv'},
    {'lbbb_location': 2},
)
```

The function selects the specified cell index, assigns marker 1, and writes `PJmarked.hdf5` with `matid` and the preserved `branch_order`; `markedcells.pvd` is written for visualization. Check the anatomical location in ParaView. Cell indices are mesh-specific; prefer serial preprocessing and verify the saved mask before parallel simulations. This function overwrites its output and does **not** preserve or generate an ischemia mask.

`createPJmodel2.py` reads `matid`, `branch_order` and `ischemia_mask` from the selected case group. The final network input must include all required datasets, even when running without ischemia. The provided `PJmarked_isch.hdf5` is the default input. A standalone PJ ischemia-marking function is not included in the top-level preprocessing module; preparing new PJ ischemia masks requires an additional verified workflow.

### 6.3 Mark myocardial ischemia

`src/preprocessing/markMyo.py` exposes `markMyo_cells(IODet, SimDet)`. It applies spherical regions `[cx, cy, cz, radius]` to cell midpoints of both EP and mechanics meshes, restricted to the requested material IDs.

```python
from heArt.src.preprocessing.markMyo import markMyo_cells
markMyo_cells(
    {'directory_me': '../BiVMesh/ischemia/',
     'casename_me': 'biv_idealized3_generalizedv11',
     'directory_ep': '../BiVMesh/ischemia/',
     'casename_ep': 'biv_idealized3_generalizedv6'},
    {'Ischemia_regions': [[-2.29651, -0.30801, -6.58009, 3.5]],
     'Ischemia_matid': [0, 1, 2]},
)
```

Run only on working copies: the function appends `<case>/ischemia_mask` directly to existing HDF5 files. Its fallback reconstructs a file containing only mesh, `matid` and `ischemia_mask`, potentially discarding fiber and boundary fields. Verify all required HDF5 groups afterward. The mask generation does not automatically update the Purkinje ischemia mask.

### 6.4 Mesh fields and fibers

`src/utils/mesh_scale_create_fiberFiles.py` provides `create_EDFibers` and `create_hdf5File`; `mesh_partitionMeshforEP_J.py` contains mesh partitioning, regional tagging and material-field utilities. These are supporting functions rather than a complete geometry-generation CLI.

The BiV mesh loaders in `oops_objects_MRC2.py` read facet boundaries, fiber/sheet/sheet-normal fields (`eF`, `eS`, `eN` or DTI variants), material markers, and additional fields where needed. Circumferential, longitudinal and radial directions (`eC`, `eL`, `eR`) support strain analysis. Check the selected loader's requirements before replacing a mesh.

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

`lbbb=True` enables the conduction modification on marked network cells. `lbbb_delay` multiplies diffusion on cells with `matid=1`: zero suppresses diffusion across those cells and a nonzero fractional value reduces it. It is not a delay in milliseconds. Changing `lbbb_location` alone does not regenerate the network marker file; use the preprocessing workflow and verify the selected cell.

### 7.2 Ischemia

`Ischemia=True` enables the prepared regional masks. The myocardial EP implementation scales diffusion in ischemic cells by `Ischemic_ep_factor` (demo: 0.01). The Purkinje EP implementation also scales its marked cells, with an internal default `Ischemic_pj_factor` of 0.1. The mechanics implementation scales passive strain energy and suppresses active stress in ischemic cells. See Section 11 for the passive-stiffness key discrepancy. Region coordinates and material IDs are preprocessing inputs, not automatic mesh regeneration commands.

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
| `run_BiV_ClosedLoop_pctrl_bidirectional_isolated.py` | Isolated EP driver |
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

### Preprocessing — `src/preprocessing/`

| File | Responsibility |
|---|---|
| `preprocess_PJ.py` | VTU-to-HDF5 conversion, branch order and endpoint export |
| `markPJ.py` | Mark selected network cell for conduction block |
| `markMyo.py` | Generate myocardial ischemia masks |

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

Key coupled HDF5 groups include `ME/mesh`, `ME/u_loading`, `ME/u`, `ME/Sactive`, `ME/t_a`, `ME/t_init`, `ME/isActive`, `ME/Eff`, `ME/fstress`, `EP/mesh`, `EP/phi`, `EP/r`, `PJ/mesh`, `PJ/phi` and `PJ/r`. The isolated runner exports the EP and PJ meshes and states rather than the full mechanics solution. Some export-helper files may be created but remain empty or unused by the isolated protocol.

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

Example activation export after an EP simulation:

```python
compute_activation(IODet=IODetails, SimDet=SimDetails)
dumpvtk(IODet=IODetails, SimDet=SimDetails,
        EP_var=[['phi', 'CG', 1]], PJ_var=[['phi', 'CG', 1]])
```

For coupled outputs, the supplied demo includes examples of `compute_strain_fast` and `compute_strain_AHA_fast` (imported under the alias `compute_strain_AHA_mpi`). The AHA function supports reference selection, including cycle-start and maximum-volume-based end-diastolic references. The demo selects `ED_reference='cycle_start'`, `LVid=[0,1]`, `RVid=2`, `PV_LV_col=2`, `n_loading_rows=25` and `R_apex=1.0`. Verify these against the actual mesh and output before using the strain results. AHA segmentation and RV segmentation functions are available; verify anatomical orientation and selected reference frame before comparing cases.

Case comparisons use `IODetails` directory mappings and `comparison_plot_mode` (`disease`, `pacing`, `ischemic_pacing`). Check manually constructed paths: some commented example expressions concatenate the output directory and case name without a separator; use `os.path.join` instead. Replace the hard-coded comparison plot destination with a writable local path. The example label `ibivp` also differs from the directory mapping `ibvp`.

## 11. Important implementation checks for this snapshot

These are observations from static source inspection, not changes made to the project.

1. **BiV mechanics region mismatch:** the demo sets `active_region=[0,1,2]` with 0=LV, 1=septum and 2=RV. The imported `MEmodel3_debug.py` accepts ventricular regions 1 and 2 and atrial regions 3 and 4 in its active-stress loop, raising `ValueError` for region 0. Reconcile the region mapping with the actual BiV mesh and restore the appropriate ventricular active-stress branch before running the coupled demo. Do not simply remove region 0, which could exclude the LV from contraction.
2. **Ischemic stiffness parameter spelling:** the demo sets `Ischemic_stiffness_factor=3.0`, whereas the active BiV residual in `MEmodel3_debug.py` reads `ischemic_stiffness_factor` (lowercase initial letter), defaulting to 2.0. Make the key consistent before using this parameter in a sensitivity study.
3. **Purkinje ischemia scaling:** `EPmodel_cpp2.py` reads `Ischemic_pj_factor`, but `createPJmodel2.py` does not forward it in the shown parameter dictionary. Changing a top-level setting alone may not change the model's default factor of 0.1.
4. **Pacing switches:** `Native_PJ_pacing` and `CRT_to_PJ` appear in the demos but are not read by the inspected source. Check native stimulation and actual capture rather than relying on these flags. Validate LBB-area stimulation separately from conventional BiVP.
5. **Mesh safety:** `markPJ_cells` overwrites its target network and does not retain `ischemia_mask`; `markMyo_cells` has a fallback that can discard auxiliary HDF5 data. Work on copies and verify all markers and fiber fields.
6. **Output safety:** simulation initialization deletes existing case output files; use unique case identifiers and separate isolated/coupled outputs.
7. **Environment and parallel reproducibility:** exact dependency versions and supported MPI sizes are not specified. Check serial and small-rank runs first, including activation patterns, global vector assembly, mask counts and solver convergence. No full simulation or performance test was performed for this README.

## 12. Suggested verification sequence

1. Confirm the environment and mesh/marker consistency, including the LV, septum, RV and annulus material IDs.
2. Run isolated baseline EP; inspect Purkinje and ventricular activation maps and times.
3. Compare forward-only and bidirectional EP under identical parameters.
4. Run LBBB and ischemic cases; verify affected regions and activation changes.
5. Test BiVP and LBB-area pacing; inspect local and global activation and retrograde capture.
6. Resolve the mechanics compatibility checks and run coupled baseline; assess pressures, volumes, ejection fractions and cycle convergence.
7. Run matched disease and pacing cases; compare pump function, global and regional strains and timing.
8. Archive configuration logs, mesh identifiers, software versions, launch command, MPI rank count and results together.

## 13. Scope and attribution

The original `heArt` README describes a FEniCS-based cardiac simulator. This updated README focuses on the supplied bidirectional BiV/CRT implementation. It does not replace the original simulation code or change any model parameters. The archive does not specify a complete dependency lockfile, license, citation metadata or validated reference dataset; obtain these from the project maintainers before external distribution or publication.
