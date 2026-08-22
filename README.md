# IceNet SIPN South Diagnostics Generator

Welcome to the IceNet SIPN South Diagnostics Generator. This Python-based project is designed to compute and visualise various [diagnostics as per the SIPN South call for contribution](https://fmassonn.github.io/sipn-south.github.io/doc/2024-2025/SIPNSouth_2024-2025_call.pdf). It covers. It can take either individual ensemble member Sea Ice Concentration or the mean and compute the necessary diagnostics for submission to SIPN South. The primary goal of this tool is to provide an easy-to-use interface for generating the diagnostic outputs in the required format for submission to [SIPN South](https://fmassonn.github.io/sipn-south.github.io/).

This project is intended for the IceNet Linux/HPC workflow. Its installation,
distribution build, CLI startup, and synthetic NetCDF regression suite are also
verified on Windows x86-64 with Python 3.10 and 3.11. Running a real submission
still requires an authorised IceNet pipeline, prediction output, and reference
data; see [Run a real diagnostic](#run-a-real-diagnostic) below.

## Table of Contents

1. [Installation](#installation)
2. [Usage](#usage)
   - [Python Diagnostics Generation](#python-sea-ice-area-calculation)
   - [Plotting Sea Ice Area Time Series](#plotting-sea-ice-area-time-series)
   - [CLI Diagnostics Generation](#cli-diagnostics-generation)
3. [Contributing](#contributing)
4. [License](#license)

## Installation

Use the supplied conda-forge environment to install the native NetCDF and
UDUNITS dependencies required by IceNet/Iris. `micromamba` and `conda` use the
same `environment.yml`; replace `micromamba` with `conda` if preferred.

```bash
git clone https://github.com/icenet-ai/icenet-sipn-south.git
cd icenet-sipn-south
micromamba create -y -p ./.venv -f environment.yml
micromamba run -p ./.venv python -m pip install -e ".[dev]"
```

The environment pins a TensorFlow 2.15-compatible TensorFlow Probability
release and a Click release compatible with `copernicusmarine`.

### Run a real diagnostic

The diagnostic CLI reads an existing IceNet prediction; it does not train a
model or create a forecast itself. Before running it, provide all of the
following:

- an authorised IceNet-pipeline root directory;
- the named prediction under that pipeline's results directory;
- an initialisation date of 30 November; and
- a truthful, filename-safe `--group-name` for the actual participating group
  or individual.

For example:

```bash
micromamba run -p ./.venv icenet_sipnsouth_diagnostics \
  /path/to/icenet-pipeline fc.2024-11-30_south 2024-11-30 \
  --group-name "Example-Group" -d 1,2,3 -m ensemble
```

The command writes local diagnostic files only. It does not submit anything to
SIPN South; review generated files and use the organiser's authorised
submission process separately.

### Test, build, and verify

Run these gates before distributing or submitting outputs:

```bash
micromamba run -p ./.venv python -m pytest -q
micromamba run -p ./.venv python -m build
micromamba run -p ./.venv python -m pip check
micromamba run -p ./.venv icenet_sipnsouth_diagnostics --help
```

The regression suite uses synthetic grids and includes a real NetCDF
write/reopen check for Diagnostic 3. It does not prove that an unprovided
forecast has the expected grid, masks, or SIPN organiser acceptance.

## Usage

### Python: Sea Ice Area Calculation

The `SIPNSouthOutputs` class is at the core of this project. It provides methods to compute daily and monthly sea ice area (SIA) from IceNet model outputs, OSI-SAF observations, or IceNet ensemble runs.

As a prerequisite, [`icenet`](https://github.com/icenet-ai/icenet) should be installed in the Python environment.

If Masks data has not previously been downloaded with IceNet, run:

```bash
icenet_data_masks south
```

If hindcasting, the observational OSI-SAF data should already be downloaded. E.g.:

```bash
icenet_data_sic south -d 2022-12-1 2022-2-28
```

Here's a basic example of how to use this package to generate the diagnostic outputs for SIPN South submission:

```python
from icenet_sipn_south import SIPNSouthOutputs

# Location of the icenet-pipeline with the prediction outputs
root = "../../pipeline"

# Name of the prediction run, found under `pipeline/results/predict/`
predict_name = "fc.2024-11-30_south"

# SIPN South submissions initialise on 30 November. The output calendar runs
# from 1 December through the final day of February in the following year.
forecast_init_date = "2024-11-30"

# Omit this to derive the 90- or 91-day SIPN window (91 if February is a leap month).
forecast_leadtime = None

# This is written into every output filename. It is not evidence of authority
# to submit for the named group; use only a truthful participating identity.
group_name = "Example-Group"
method = "mean"

prediction = SIPNSouthOutputs(prediction_pipeline_path=root,
                        prediction_name=predict_name,
                        forecast_init_date=forecast_init_date,
                        forecast_leadtime=forecast_leadtime, # Optional calendar-derived default
                        hemisphere="south", # This code is meant for the Southern hemisphere
                        get_obs=True, # Set to False if not hindcasting or OSI-SAF
                                      # observational data not already downloaded
                        group_name=group_name,
                        )

# Diagnostic 1
# Antarctic (circumpolar) daily mean sea-ice area from December 1st through the
# final day of February, including 90 or 91 daily values as the calendar requires.
prediction.diagnostic_1(method=method)

# Diagnostic 2
# Antarctic daily mean sea-ice area per 10° longitude bin over the same calendar window.
prediction.diagnostic_2(method=method)

# Diagnostic 3
# Antarctic daily mean sea-ice concentration: a NetCDF file with one timestep per
# day from December 1st through the final day of February.
prediction.diagnostic_3(method=method)
```

### Plotting Sea Ice Area Time Series

Once you've computed the SIA data by generating `diagnostic_1`, you can generate a time series plot using the `plot_sia()` method:

```python
prediction.plot_sia()
```

This will produce an interactive plot showing mean sea ice area from the IceNet model, along with optional ensemble run results and observed SIA from OSI-SAF (if available).

### CLI: Diagnostics Generation (Option 1)

A simpler approach would be to use the command line option.

To generate diagnostics for the 2024 initialisation (assuming prediction netCDF output is read and located under `./pipeline/results/forecasts/`), provide a truthful group or individual attribution:

```bash
$ ./generate_diagnostics.sh "Example-Group" 2024 2024
```

To generate diagnostics for a continuous year range (i.e., for all years between the two, inclusive of start and end years):

```bash
$ ./generate_diagnostics.sh "Example-Group" 2017 2024
```

This will generate diagnostics for the 2017–2024 initialisations, assuming these
predictions have already been generated using IceNet. The script derives the
calendar-correct 90- or 91-day leadtime when no optional leadtime is supplied.

### CLI: Diagnostics Generation (Option 2)

The above BASH script effectively calls the following command. If you'd like more control over the options compared the to the default:

```bash
$ icenet_sipnsouth_diagnostics ../../pipeline fc.2024-11-30_south 2024-11-30 --group-name "Example-Group" -d 1,2,3 -p -m ensemble
```

`--group-name` is required for all CLI submissions and is used literally in the
output filename. The command validates that it is a safe filename component but
cannot verify that the caller is authorised to submit for that group.

To get help on what the default and optional arguments do:

```bash
$ icenet_sipnsouth_diagnostics --help
usage: icenet_sipnsouth_diagnostics [-h] --group-name GROUP_NAME [-d DIAGNOSTICS] [-fl FORECAST_LEADTIME] [-go] [-m {ensemble,mean}] [-p] pipeline_path predict_name forecast_init_date

positional arguments:
  pipeline_path         Path to the root IceNet-pipeline directory
  predict_name          Name of prediction (found under `pipeline/results/predict/`)
  forecast_init_date    SIPN forecast initialisation date in ISO format (must be 30 November)

options:
  -h, --help            show this help message and exit
  --group-name GROUP_NAME
                        Required output attribution for the participating group or individual.
  -d DIAGNOSTICS, --diagnostics DIAGNOSTICS
                        Comma separated list of diagnostics to run, Options: `1,2,3`
  -fl FORECAST_LEADTIME, --forecast_leadtime FORECAST_LEADTIME
                        Optional forecast-day count. The default is the calendar-derived
                        1 December through final-February SIPN South window.
  -go, --get-obs        Whether to include OSI-SAF observational data in plot/processing
  -m {ensemble,mean}, --method {ensemble,mean}
                        Whether to process individual ensemble members or the ensemble mean
  -p, --plot            Whether to show any plots
```

## Documentation

To build and view the Sphinx documentation, generate and open the HTML documentation via the following commands:

```bash
make html
make open
```

## Contributing

Contributions are welcome! If you encounter any bugs or have suggestions for improvement, please submit an issue or pull request. To contribute:

1. Fork this repository.
2. Create a new branch: `git checkout -b new-branch`.
3. Make your changes and commit them: `git commit -m 'Commit message'`.
4. Push to the branch: `git push origin new-branch`.
5. Submit a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.

---
