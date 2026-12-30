#!/bin/bash
# Usage: ./run_suite.sh NAME EVENT_TEMPLATE X Y CALDATE REG [data options]
if [ $# -lt 6 ]; then sed -n 2p "$0"; exit 1; fi
name=$1; events=$2; x=$3; y=$4; cal=$5; reg=$6; shift 6
mkdir -p logs
for cut in ${CUTS:-nocut}; do
    for model in ${MODELS:-unpolarized constant rotating energy-rotating pd-energy pd-time}; do
        log="logs/${name}_${cut}__${model}.log"
        if grep -q "^Finished model" "$log" 2>/dev/null; then
            echo "$(date +%H:%M) $name $cut $model already done"; continue
        fi
        # Set aside the output folder of an interrupted run
        old=$(sed -n "s/.*output will be saved to '\(.*\)'.*/\1/p" "$log" 2>/dev/null | tail -1)
        [ -n "$old" ] && [ -d "$old" ] && mv "$old" "${old}_partial_$(date +%Y%m%d%H%M%S)"
        opts=(--source "$name" --eventdir "$events" --x-center "$x" --y-center "$y"
              --modfact "$cal" --reg "$reg")
        [ "$cut" = bgcut ] && opts+=(--mu-model curve --bg-flag)
        [ "$model" = unpolarized ] || opts+=(--nlive "${NLIVE:-500}")
        opts+=("$@")
        echo "$(date +%H:%M) $name $cut $model"
        python3 -W ignore queen-bee.py "$model" "${opts[@]}" > "$log" 2>&1 || echo "    FAILED: see $log"
    done
done
