@.ai-instructions/AGENTS.md

# TTSIM

## Shared standards

Project tier: A (full).

These files bind as much as this one. Read every matching row before your first edit,
test or review in that area, unless its text is already in your context: Claude Code
loads the `@` file above by itself, Codex does not. Name the files you read in your
final report and in any handoff.

| Before you work on                                                        | Read in full                                 |
| ------------------------------------------------------------------------- | -------------------------------------------- |
| Anything in this repository                                               | `.ai-instructions/AGENTS.md`                 |
| Equations, probability laws, numerical tolerances                         | `.ai-instructions/modules/math.md`           |
| JAX arrays, `xnp` code, `jit`/`vmap`/`grad`, precision                    | `.ai-instructions/modules/jax.md`, `math.md` |
| Functions combined by dags: argument names, removed or replaced functions | `.ai-instructions/modules/dags.md`           |
| Type aliases, exception classes, `@beartype` or its errors, `__init__.py` | `.ai-instructions/modules/beartype.md`       |
| pandas code                                                               | `.ai-instructions/modules/pandas.md`         |
| Figures                                                                   | `.ai-instructions/modules/plotting.md`       |
| CUDA environments in `pyproject.toml`                                     | `.ai-instructions/modules/pixi-cuda.md`      |

## Overview

TTSIM (Taxes and Transfers SIMulator backend) provides the computing engine for GETTSIM,
the German Taxes and Transfers Simulator. It uses a DAG-based architecture to compute
tax and benefit calculations with support for NumPy and JAX backends.

## Development Commands

This project uses [pixi](https://pixi.sh) for environment management.

```bash
# Run tests (NumPy backend)
pixi run -e py314 tests

# Run tests (JAX backend)
pixi run -e py314-jax tests-jax

# Run a single test file
pixi run -e py314 pytest tests/test_main.py

# Run a single test
pixi run -e py314 pytest tests/test_main.py::test_function_name -v

# Type checking with ty (runs as pre-commit hooks against the py314 and
# py314-jax environments; requires both to be installed)
prek run ty --all-files
prek run ty-jax --all-files

# Available environments: py312, py313, py314, py314-jax, py314-cuda
```

Before finishing any task that modifies code, always run these two verification steps in
order:

1. `pixi run -e py314-jax prek run --all-files` (quality checks: linting, formatting,
   yaml, type checking with ty under both backends, etc.)
1. `pixi run -e py314 tests`, then `pixi run -e py314-jax tests-jax` (full test suite on
   NumPy and on JAX; one suite at a time)

Pre-commit hooks run automatically via pre-commit.ci. Linting uses Ruff with `ALL` rules
enabled.

## Architecture

### Two-Level DAG System (see GEP 7)

1. **Interface DAG** (`src/ttsim/interface_dag_elements/`): High-level orchestration
   connecting inputs to outputs. Key nodes include:

   - `policy_date`: Date for which the policy environment is set up
   - `orig_policy_objects`: All functions and parameters shipped with the system
   - `policy_environment`: Functions/parameters relevant at the policy date
   - `input_data`: User-provided data (via DataFrame + mapper or direct pytree)
   - `tt_targets`: Which outputs to compute
   - `specialized_environment`: Combines policy environment with data, processes
     parameters, builds the TT DAG
   - `results`: Final outputs in user-requested format
   - `templates`: Helpers for constructing input data mappers

1. **TT DAG** (`src/ttsim/tt/`): The core computation layer built within
   `specialized_environment`. Contains `ColumnObject` subclasses that operate on data
   columns:

   - `PolicyFunction`: Main computation functions (auto-vectorized from scalar
     definitions)
   - `PolicyInput`: Input data declarations
   - `AggByGroupFunction`, `AggByPIDFunction`: Aggregation functions
   - `ParamFunction`, `ParamObject`: Parameter processing (scalars or dictionaries, not
     columns)

### Entry Point Flow (see GEP 7)

`ttsim.main()` in `entry_point.py` is the single entry point. Users specify:

- `main_target` or `main_targets`: What to compute (use `MainTarget` for autocompletion)
- `policy_date_str`: Date for the policy environment (ISO format `YYYY-MM-DD`)
- `input_data`: User data (via `InputData` helper classes)
- `tt_targets`: Which tax/transfer outputs to compute (via `TTTargets`)

The function:

1. Harmonizes inputs into qualified names (qnames)
1. Loads interface functions from `interface_dag_elements/`
1. Builds the interface DAG using the `dags` library
1. Creates a combined function with `dags.concatenate_functions()`
1. Executes and returns the requested `main_target(s)`

### Backend Abstraction

The `backend` parameter (`"numpy"` or `"jax"`) controls computation:

- `xnp(backend)`: Returns numpy or jax.numpy module
- `dnp(backend)`: Returns module for data operations
- PolicyFunctions are automatically vectorized based on `vectorization_strategy`

### Key Conventions (see GEPs 1, 2, 4, 6)

- **Qualified names (qnames)**: Double-underscore separated paths (e.g.,
  `"housing_benefits__amount"`)
- **Tree paths**: Tuple representation of the same (e.g.,
  `("housing_benefits", "amount")`)
- **`p_id`**: Primary person identifier, must be present in all data
- **Group identifiers (`[x]_id`)**: Columns ending in `_id` where `[x]` != `p` identify
  groupings of individuals. Values repeat for all individuals in a group.
- **Person pointers (`p_id_[x]`)**: References to another individual's `p_id` (e.g.,
  `p_id_parent_1` for parent 1, `p_id_recipient` for benefit recipient). Value of -1
  indicates no link.
- **Time unit suffixes**: `_y`, `_q`, `_m`, `_w`, `_d` for year, quarter, month, week,
  day
- **Aggregation level suffixes**: `_[x]`, etc. indicating the unit of aggregation
- **Suffix ordering**: Time unit before aggregation level (e.g., `betrag_m_[x]` =
  monthly amount at x level)
- **Auto-aggregation**: If `my_col` exists and `my_col_[x]` is requested, a sum
  aggregation is auto-generated

### Test Structure

- `tests/`: Main test suite for ttsim-backend
- `src_mettsim/tests_middle_earth/`: Tests for the example "Middle Earth" policy
  implementation
- Use pixi environment `py314` (numpy, current Python), `py312` (numpy, oldest supported
  Python), `py314-jax` (Jax, CPU) or `py314-cuda` (Jax, CUDA) to select Python version
  and backend
- Markers: `@pytest.mark.skipif_jax`, `@pytest.mark.skipif_numpy`

### mettsim Package

`src_mettsim/` contains an example implementation ("Middle Earth" fictional tax system)
demonstrating how to build a policy environment using TTSIM primitives. It's installed
as a separate editable package.

## Relevant GEPs

The
[GETTSIM Enhancement Protocols](https://github.com/ttsim-dev/gettsim/tree/main/docs/geps)
define conventions that ttsim implements:

- **GEP 1**: Naming conventions (identifiers, German names, time/unit suffixes)
- **GEP 2**: Internal data representation (1-d arrays, group identifiers, person
  pointers)
- **GEP 3**: Parameters of the taxes and transfers system (YAML structure, types)
- **GEP 4**: DAG-based computational backend (core ttsim architecture)
- **GEP 5**: Optional rounding via `RoundingSpec`
- **GEP 6**: Unified architecture (namespaces, qualified names, `start_date`/`end_date`
  for functions)
- **GEP 7**: User interface (`main()` function, `MainTarget`, input/output handling)
- **GEP 8**: Piecewise polynomials
- **GEP 9**: Runtime type checking and the split into user and canonical types
- **GEP 10**: Units and dimensionality
