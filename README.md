# IceNet SIPN South Diagnostics Generator

Welcome to the IceNet SIPN South Diagnostics Generator. This Python-based project is designed to compute and visualise various [diagnostics as per the SIPN South call for contribution](https://fmassonn.github.io/sipn-south.github.io/doc/2024-2025/SIPNSouth_2024-2025_call.pdf). It covers. It can take either individual ensemble member Sea Ice Concentration or the mean and compute the necessary diagnostics for submission to SIPN South. The primary goal of this tool is to provide an easy-to-use interface for generating the diagnostic outputs in the required format for submission to [SIPN South](https://fmassonn.github.io/sipn-south.github.io/).

This has only been tested on a Linux x86 system.

## Table of Contents

1. [Installation](#installation)
2. [Usage](#usage)
   - [Python Diagnostics Generation](#python-sea-ice-area-calculation)
   - [Plotting Sea Ice Area Time Series](#plotting-sea-ice-area-time-series)
   - [CLI Diagnostics Generation](#cli-diagnostics-generation)
3. [Contributing](#contributing)
4. [License](#license)

## Installation

To use this tool, first clone the repository and install its dependencies using pip:

```bash
git clone https://github.com/icenet-ai/icenet-sipn-south.git
cd icenet-sipn-south
pip install -e .[docs]
```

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
