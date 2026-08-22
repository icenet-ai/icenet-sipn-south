#!/bin/bash

# This script generates diagnostics 1-3 for SIPN South submission.
# It expects an icenet pipeline directory in the root called 'icenet-pipeline/'
# which has the prediction output netCDF generated prior to being run
# under './icenet-pipeline/results/forecasts'

# Required attribution written into every SIPN submission filename. Supplying a
# value does not establish submission authority for a group or institution.
export GROUP_NAME=${1:?"Usage: $0 GROUP_NAME YEAR_START YEAR_END [DIAGNOSTICS] [METHOD] [FORECAST_LEADTIME]"}
# Start year to process
export YEAR_START=${2:?"YEAR_START is required"}
# End year to process
export YEAR_END=${3:?"YEAR_END is required"}
# Which SIPN South Diagnostics to generate (comma separated), Options: 1,2,3
export DIAGNOSTICS=${4:-"1,2,3"}
# Whether to use SIC mean or process individual ensemble SIC forecast predictions.
export METHOD=${5:-"ensemble"}
# Optional explicit leadtime. If omitted, the CLI derives the correct 90- or
# 91-day December-to-February window from each forecast year.
export FORECAST_LEADTIME=${6:-}

LEADTIME_ARGS=()
if [[ -n "${FORECAST_LEADTIME}" ]]; then
    LEADTIME_ARGS=(-fl "${FORECAST_LEADTIME}")
fi

# Loop through and generate diagnostics for specified years
for ((i=$YEAR_START;i<=$YEAR_END;i++))
do
    YEAR=$i
    echo Processing ${YEAR}
    icenet_sipnsouth_diagnostics ./icenet-pipeline fc.${YEAR}-11-30_south ${YEAR}-11-30 --group-name "${GROUP_NAME}" -d "${DIAGNOSTICS}" -m "${METHOD}" "${LEADTIME_ARGS[@]}"
    #icenet_sipnsouth_diagnostics ./icenet-pipeline fc.${YEAR}-11-30_south ${YEAR}-11-30 --group-name "${GROUP_NAME}" -d "${DIAGNOSTICS}" -p -m "${METHOD}" "${LEADTIME_ARGS[@]}"
done
