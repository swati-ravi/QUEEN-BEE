#!/bin/bash
# Usage: ./run_all.sh LIST_FILE [number of observations to run at once]
list=$(sed -E 's/#.*//; s/[[:space:]]+$//; /^[[:space:]]*$/d' "$1")
bad=0
while read -r name events x y cal reg extra; do
    [ -n "$reg" ] || { echo "Incomplete line: $name"; bad=1; continue; }
    for d in 1 2 3; do
        f=${events/\{0\}/$d}
        [ -f "$f" ] || { echo "$name: missing $f"; bad=1; }
    done
done <<< "$list"
dup=$(awk '{print $1}' <<< "$list" | sort | uniq -d)
[ -z "$dup" ] || { echo "Repeated names: $dup"; bad=1; }
[ $bad = 0 ] || { echo "Fix the list and try again. Nothing was run."; exit 1; }
xargs -P "${2:-1}" -L 1 ./run_suite.sh <<< "$list"
