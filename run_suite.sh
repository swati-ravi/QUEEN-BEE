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
        # Continue an interrupted run from its checkpoint, or set its folder aside if it has none
        old=$(sed -n "s/.*output will be saved to '\(.*\)'.*/\1/p" "$log" 2>/dev/null | tail -1)
        resume=
        if [ -n "$old" ] && [ -d "$old" ]; then
            if ls "$old"/*_resume.pickle > /dev/null 2>&1; then resume=yes
            else mv "$old" "${old}_partial_$(date +%Y%m%d%H%M%S)"; fi
        fi
        opts=(--source "$name" --eventdir "$events" --x-center "$x" --y-center "$y"
              --modfact "$cal" --reg "$reg")
        [ "$cut" = bgcut ] && opts+=(--mu-model curve --bg-flag)
        [ "$model" = unpolarized ] || opts+=(--nlive "${NLIVE:-500}")
        opts+=("$@")
        if [ "$resume" ]; then opts+=(--resume); else : > "$log"; fi
        echo "$(date +%H:%M) $name $cut $model${resume:+ (continuing)}"
        python3 -W ignore queen-bee.py "$model" "${opts[@]}" >> "$log" 2>&1 || echo "    FAILED: see $log"
    done
done
