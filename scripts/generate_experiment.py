#!/usr/bin/env python3

import argparse
import pathlib
import tomllib
import math

def shell_bool(value):
    if not isinstance(value, bool):
        raise TypeError(f"Expected boolean value, got {value!r}")
    return "true" if value else "false"


def write_experiment_args(cfg, experiment, output_path, atmosphere_path):
    runtime = require(cfg, "runtime")

    leader = require(runtime, "leader")
    resample = require(runtime, "resample")
    chatty = require(runtime, "chatty")
    output_interval = require(runtime, "output_interval")

    if isinstance(output_interval, bool) or not isinstance(output_interval, int):
        raise TypeError(f"[runtime].output_interval must be an integer, got {output_interval!r}")
    if output_interval <= 0:
        raise ValueError(f"[runtime].output_interval must be positive, got {output_interval}")

    text = f"""#!/usr/bin/env bash

export EXPERIMENT_NAME="{experiment}"
export RUNTIME_LEADER="{shell_bool(leader)}"
export RUNTIME_RESAMPLE="{shell_bool(resample)}"
export RUNTIME_CHATTY="{shell_bool(chatty)}"
export RUNTIME_OUTPUT_INTERVAL="{output_interval}"
export ATMOSPHERE_FILE="{atmosphere_path.resolve()}"
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text)

def write_atmosphere_ini(cfg, output_path):
    atmosphere = require(cfg, "atmosphere")
    gases = require(atmosphere, "gases")

    if not isinstance(gases, list):
        raise TypeError("[atmosphere].gases must be a list")

    if len(gases) == 0:
        raise ValueError("Atmosphere must contain at least one gas")

    total_ratio = sum(float(gas["ratio"]) for gas in gases)

    if abs(total_ratio - 1.0) > 1.0e-6:
        raise ValueError(
            f"Atmosphere gas ratios should sum to 1.0, got {total_ratio}"
        )

    names = []
    ratios = []
    types = []
    files = []

    for gas in gases:
        names.append(gas["name"])
        ratios.append(float(gas["ratio"]))
        types.append(int(gas["type"]))
        files.append(gas["file"])

    lines = []

    lines.append("== FILE DEFINING ATMOSPHERE IN WHICH WE SIMULATE ==")
    lines.append("-- total number of gases --")
    lines.append(str(len(gases)))

    lines.append("-- name of gases --")
    lines.extend(names)

    lines.append("-- ratio --")
    lines.extend(f"{r:.17g}" for r in ratios)

    lines.append("-- gas type --")
    lines.extend(str(t) for t in types)

    lines.append("-- files --")
    lines.extend(files)

    lines.append("EOF")
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))

def require(table, key):
    if key not in table:
        raise KeyError(f"Missing required key: {key}")
    return table[key]




def cpp_real(value, suffix=""):
    """
    Format a Python int/float as a valid C++ floating-point literal.

    Examples:
      0        -> 0.0
      0.0      -> 0.0
      760.0    -> 760.0
      1e-11    -> 9.9999999999999994e-12
      760.0,f  -> 760.0f
    """
    if not isinstance(value, (int, float)):
        raise TypeError(f"Expected int or float, got {type(value).__name__}: {value}")

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"Non-finite floating-point value is not allowed: {value}")

    text = f"{value:.17g}"

    # If Python formatted 760.0 as "760", then appending "f" would produce
    # invalid C++ like "760f". Add ".0" to make it "760.0f".
    if "e" not in text.lower() and "." not in text:
        text += ".0"

    return text + suffix


def cpp_int(value):
    """
    Format a Python value as a C++ integer literal.
    """
    if not isinstance(value, int):
        raise TypeError(f"Expected int, got {type(value).__name__}: {value}")
    return str(value)

def validate_swarm(cfg):
    """A swarm experiment must not contain anything that breaks swarm
    conditions or that relies on the (now unused) domain boundaries."""
    problems = []
    if require(cfg, "photoionisation").get("enabled"):
        problems.append("[photoionisation].enabled must be false")
    if require(cfg, "background_ionisation").get("enabled"):
        problems.append("[background_ionisation].enabled must be false")
    runtime = require(cfg, "runtime")
    if runtime.get("leader"):
        problems.append("[runtime].leader must be false (the leader field lives on the Poisson grid)")
    if runtime.get("resample"):
        problems.append("[runtime].resample must be false (resampling bins on the grid and "
                        "drops particles outside the domain)")
    if problems:
        raise ValueError("Invalid swarm experiment:\n  - " + "\n  - ".join(problems))


def write_init_conditions(cfg, experiment, output_path):
    
    grid = require(cfg, "grid")
    simulation = require(cfg, "simulation")
    particles = require(cfg, "particles")
    physics = require(cfg, "physics")
    dummy_ion = require(cfg, "dummy_ion")
    gaussian = require(cfg, "gaussian")
    background = require(cfg, "background_ionisation")
    photo = require(cfg, "photoionisation")
    leader = require(cfg, "leader")

    grid_delta = require(grid, "grid_delta")
    sizex = require(grid, "sizex")
    sizey = require(grid, "sizey")
    sizez = require(grid, "sizez")

    end_time = require(simulation, "end_time")

    # Swarm (transport) experiment: no space charge, no field interpolation,
    # no domain boundaries, particle output only. Optional; defaults to false.
    swarm = simulation.get("swarm", False)
    if not isinstance(swarm, bool):
        raise TypeError(f"[simulation].swarm must be true or false, got {swarm!r}")
    if swarm:
        validate_swarm(cfg)

    max_electrons = require(particles, "max_electrons")

    n_amb = require(physics, "n_amb")
    initial_energy_eV = require(physics, "initial_energy_eV")

    ionisation_scheme = require(physics, "ionisation_scheme")
    valid_schemes = ("Opal", "Uniform")
    if ionisation_scheme not in valid_schemes:
        raise ValueError(
            f"[physics].ionisation_scheme must be one of {valid_schemes}, got {ionisation_scheme!r}"
        )

    background_field_x = require(physics, "background_field_x")
    background_field_y = require(physics, "background_field_y")
    background_field_z = require(physics, "background_field_z")

    default_mass = require(dummy_ion, "default_mass")
    default_charge = require(dummy_ion, "default_charge")

    lambda_ = require(gaussian, "lambda")
    density = require(gaussian, "density")

    background_ionisation_enabled = require(background, "enabled")
    if not isinstance(background_ionisation_enabled, bool):
        raise TypeError(
            f"[background_ionisation].enabled must be true or false, got {background_ionisation_enabled!r}"
        )
    back_density = require(background, "back_density")

    photoionisation_enabled = require(photo, "enabled")
    if not isinstance(photoionisation_enabled, bool):
        raise TypeError(
            f"[photoionisation].enabled must be true or false, got {photoionisation_enabled!r}"
        )
    ambient_pressure = require(photo, "ambient_pressure")
    quenching_pressure = require(photo, "quenching_pressure")

    leader_a = require(leader, "leader_a")
    leader_b = require(leader, "leader_b")

    # Basic validation
    if sizex <= 0 or sizey <= 0 or sizez <= 0:
        raise ValueError("Grid sizes must be positive")

    if grid_delta <= 0:
        raise ValueError("grid_delta must be positive")

    if max_electrons <= 0:
        raise ValueError("max_electrons must be positive")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = f"""#pragma once

#include <cmath>
#include <iostream>
#include <cstddef>
#include "constants.hpp"

struct InitConditions {{

    // Selected experiment
    static constexpr const char* experiment_name = "{experiment}";

    // Grid cell
    static constexpr double grid_delta = {cpp_real(grid_delta)};
    static constexpr double grid_cell_volume = grid_delta * grid_delta * grid_delta;

    // Grid geometry
    static constexpr int sizex = {cpp_int(sizex)};
    static constexpr int sizey = {cpp_int(sizey)};
    static constexpr int sizez = {cpp_int(sizez)};
    static constexpr int max_grid_size = sizez;

    // Physical domain geometry
    static constexpr double l_x = sizex * grid_delta;
    static constexpr double l_y = sizey * grid_delta;
    static constexpr double l_z = sizez * grid_delta;

    // Cell geometry for resampling
    static constexpr int cell_x = sizex;
    static constexpr int cell_y = sizey;
    static constexpr int cell_z = sizez;
    static constexpr size_t ncells =
        static_cast<size_t>(cell_x) *
        static_cast<size_t>(cell_y) *
        static_cast<size_t>(cell_z);
    static constexpr double cell_dx = grid_delta;
    static constexpr double cell_dy = grid_delta;
    static constexpr double cell_dz = grid_delta;

    // Simulation times
    static constexpr float end_time = {cpp_real(end_time, "f")};

    // Swarm experiment: background field only, unbounded domain,
    // no Poisson solve, no grid outputs
    static constexpr bool swarm = {"true" if swarm else "false"};

    // Particle setup
    static constexpr size_t max_electrons = {cpp_int(max_electrons)};
    static constexpr size_t max_ions = max_electrons;

    // Physics setup
    static constexpr float n_amb = {cpp_real(n_amb, "f")};

    static constexpr double initial_energy = {cpp_real(initial_energy_eV)} * constants::electron_volt;

    // Energy sharing in ionisation: Opal (needs shape parameter per gas) or Uniform
    enum class IonisationScheme {{ Opal, Uniform }};
    static constexpr IonisationScheme ionisation_scheme = IonisationScheme::{ionisation_scheme};

    static constexpr double background_field_x = {cpp_real(background_field_x)};
    static constexpr double background_field_y = {cpp_real(background_field_y)};
    static constexpr double background_field_z = {cpp_real(background_field_z)};

    // Dummy ion params
    static constexpr double default_mass = {cpp_real(default_mass)};
    static constexpr int default_charge = {cpp_int(default_charge)};

    // Gaussian
    static constexpr float lambda = {cpp_real(lambda_, "f")};
    static constexpr float density = {cpp_real(density, "f")};

    // Background ionisation
    static constexpr bool background_ionisation_enabled = {"true" if background_ionisation_enabled else "false"};
    static constexpr float back_density = {cpp_real(back_density, "f")};

    // Photoionisation
    static constexpr bool photoionisation_enabled = {"true" if photoionisation_enabled else "false"};
    static constexpr float ambient_pressure = {cpp_real(ambient_pressure, "f")};
    static constexpr float quenching_pressure = {cpp_real(quenching_pressure, "f")};
    static constexpr float quenching_factor =
        quenching_pressure / (ambient_pressure + quenching_pressure);

    // Leader field
    static constexpr double leader_a = {cpp_real(leader_a)};
    static constexpr double leader_b = {cpp_real(leader_b)};
    static constexpr double leader_ox = l_x / 2.0;
    static constexpr double leader_oy = l_y / 2.0;
    static constexpr double leader_oz = l_z / 2.0;
}};
"""

    output_path.write_text(text)

def write_lumi_script(cfg, output_path):
    slurm = require(cfg, "slurm")

    job_name = require(slurm, "job_name")
    partition = require(slurm, "partition")
    time = require(slurm, "time")
    nodes = require(slurm, "nodes")
    ntasks_per_node = require(slurm, "ntasks_per_node")
    gpus_per_node = require(slurm, "gpus_per_node")
    cpus_per_task = require(slurm, "cpus_per_task")
    account = require(slurm, "account")

    text = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=output_%j.txt
#SBATCH --error=error_%j.txt
#SBATCH --partition={partition}
#SBATCH -c {cpus_per_task}
#SBATCH --gpus-per-node={gpus_per_node}
#SBATCH --ntasks-per-node={ntasks_per_node}
#SBATCH --nodes={nodes}
#SBATCH --time={time}
#SBATCH --account={account}
#SBATCH --hint=nomultithread

source ./generated/experiment_args.sh

echo "Running experiment: $EXPERIMENT_NAME"

srun -c {cpus_per_task} --ntasks-per-node={ntasks_per_node} ./gpu-affinity.sh ./particles \\
    --leader "$RUNTIME_LEADER" \\
    --resample "$RUNTIME_RESAMPLE" \\
    --chatty "$RUNTIME_CHATTY" \\
    --output-interval "$RUNTIME_OUTPUT_INTERVAL" \\
    --atmosphere "$ATMOSPHERE_FILE"

echo "Done."
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text)
    output_path.chmod(0o755)

def write_borg_script(cfg, output_path):
    """Slurm script for borg (NVIDIA A10s, gcc-12 + nvcc build)."""
    slurm = require(cfg, "slurm")

    job_name = require(slurm, "job_name")
    time = require(slurm, "time")
    nodes = require(slurm, "nodes")
    ntasks_per_node = require(slurm, "ntasks_per_node")
    gpus_per_node = require(slurm, "gpus_per_node")
    cpus_per_task = require(slurm, "cpus_per_task")

    # Optional on borg: only written if present in the toml
    partition = slurm.get("partition")
    account = slurm.get("account")

    ntasks = nodes * ntasks_per_node

    optional = ""
    if partition:
        optional += f"#SBATCH --partition={partition}\n"
    if account:
        optional += f"#SBATCH --account={account}\n"

    text = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=output_%j.txt
#SBATCH --error=error_%j.txt
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={ntasks_per_node}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --gres=gpu:{gpus_per_node}
#SBATCH --time={time}
{optional}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source ./generated/experiment_args.sh

echo "Running experiment: $EXPERIMENT_NAME"
nvidia-smi -L
srun --ntasks={ntasks} --gres=gpu:{gpus_per_node} --gpu-bind=none nvidia-smi -L
srun --ntasks={ntasks} --ntasks-per-node={ntasks_per_node} --cpus-per-task={cpus_per_task} \\
     --gres=gpu:{gpus_per_node} --gpu-bind=none \\
     ./particles \\
    --leader "$RUNTIME_LEADER" \\
    --resample "$RUNTIME_RESAMPLE" \\
    --chatty "$RUNTIME_CHATTY" \\
    --output-interval "$RUNTIME_OUTPUT_INTERVAL" \\
    --atmosphere "$ATMOSPHERE_FILE"

echo "Done."
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text)
    output_path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--experiment", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--init-output", required=True)
    parser.add_argument("--atmosphere-output", required=True)
    parser.add_argument("--args-output", required=True)
    parser.add_argument("--script-output", required=True)

    args = parser.parse_args()

    config_path = pathlib.Path(args.config)

    init_output_path = pathlib.Path(args.init_output)
    atmosphere_output_path = pathlib.Path(args.atmosphere_output)
    args_output_path = pathlib.Path(args.args_output)
    script_output_path = pathlib.Path(args.script_output)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("rb") as f:
        cfg = tomllib.load(f)

    write_init_conditions(cfg, args.experiment, init_output_path)
    write_atmosphere_ini(cfg, atmosphere_output_path)
    write_experiment_args(cfg, args.experiment, args_output_path, atmosphere_output_path)
    slurm_writers = {
        "lumi": write_lumi_script,
        "borg": write_borg_script,
    }
    system = require(cfg, "slurm").get("system", "lumi")
    if system not in slurm_writers:
        raise ValueError(
            f"[slurm].system must be one of {tuple(slurm_writers)}, got {system!r}"
        )
    slurm_writers[system](cfg, script_output_path)

if __name__ == "__main__":
    main()