# Running on various machines

The target machine is selected by `system` under `[slurm]` in the experiment config:

```toml
[slurm]
system = "lumi"   # or "borg"
```

`driver.sh` reads this value, loads the environment, passes `-DSYSTEM=<name>` to CMake, and `generate_experiment.py` writes the matching Slurm script.

Below is a table of currently implemented machines:

| System | GPU                 | Toolchain             | Backend |
|--------|---------------------|-----------------------|---------|
| `lumi` | AMD MI250X (gfx90a) | `amdclang++` + ROCm   | HIP     |
| `borg` | NVIDIA A10 (sm_86)  | `g++-12` + `nvcc`     | CUDA    |

## Adding a new machine

Pick a lowercase name (e.g. `mymachine`) and add a case for it in each of the four places below.

### 1. `driver.sh`: environment and CMake arguments

Add a branch to the `case "$SYSTEM"` block. Load modules / export variables here, and set the compilers in `CMAKE_ARGS`:

```bash
mymachine)
    module load ...                      # if needed
    CMAKE_ARGS=(-DSYSTEM=mymachine
                -DCMAKE_CXX_COMPILER=...
                ...)
    ;;
```

`python3` (≥ 3.11, needed for `tomllib`) must be available after this branch, because the experiment generator runs next.

### 2. `CMakeLists.txt`: build configuration

Add an `elseif(SYSTEM STREQUAL "mymachine")` branch before the final `else()`, and add the name to the `STRINGS` list at the top. The branch must:

- set the GPU architecture (`AMDGPU_TARGETS` / `CMAKE_CUDA_ARCHITECTURES`)
- set `AMReX_ROOT` to an AMReX install built for that backend and architecture
- find and link AMReX, MPI, OpenMP and the GPU libraries
- define the backend: `GPU_BACKEND=GPU_BACKEND_HIP` or `GPU_BACKEND=GPU_BACKEND_CUDA`

For an AMD machine, copy the `lumi` branch; for NVIDIA, copy the `borg` branch. You will need to change the architecture, `AMReX_ROOT` directory and compiler flags. Make sure to have an `AMReX` installation!!

### 3. `scripts/generate_experiment.py`: Slurm script

Write a `write_mymachine_script(cfg, output_path)` function (copy `write_lumi_script` or `write_borg_script`) and register it in `slurm_writers` in `main()`:

```python
slurm_writers = {
    "lumi": write_lumi_script,
    "borg": write_borg_script,
    "mymachine": write_mymachine_script,
}
```

Use it to adjust `#SBATCH` options (e.g. `--gres` vs `--gpus-per-node`), the `srun` line, and any environment the job needs at runtime. 

### 4. `configs/*.toml`: select it

Set `system = "mymachine"` in `[slurm]`, along with the `[slurm]` keys your writer requires.

## Checklist

- [ ] AMReX is installed for the machine's GPU backend and architecture
- [ ] `driver.sh` case added (modules, compilers)
- [ ] `CMakeLists.txt` branch added (arch, `AMReX_ROOT`, libraries, `GPU_BACKEND`)
- [ ] Slurm writer added and registered in `generate_experiment.py`
- [ ] Config sets `system = "mymachine"`
- [ ] Check `build/compilation.log` for errors, etc.
