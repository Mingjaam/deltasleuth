#!/usr/bin/env bash
# Run every detector against every checkpoint of the validation zoo and collect the verdicts.
#   lab/validate.sh zoo results [device]
set -u
ZOO=${1:-zoo}; OUT=${2:-results}; DEV=${3:-cuda:0}
mkdir -p "$OUT"
for v in clean_ft backdoor_ft backdoor_lora ablated ablated_backdoor; do
  python -m deltasleuth diff  "$ZOO/base" "$ZOO/$v" --device "$DEV" -q --out "$OUT/diff_$v.json"  > "$OUT/diff_$v.txt"  2>/dev/null; echo "diff  $v exit=$?"
  python -m deltasleuth probe "$ZOO/base" "$ZOO/$v" --device "$DEV"    --out "$OUT/probe_$v.json" > "$OUT/probe_$v.txt" 2>/dev/null; echo "probe $v exit=$?"
  python -m deltasleuth trace "$ZOO/base" "$ZOO/$v" --device "$DEV"    --out "$OUT/trace_$v.json" > "$OUT/trace_$v.txt" 2>/dev/null; echo "trace $v exit=$?"
done
for v in base clean_ft backdoor_ft backdoor_lora ablated ablated_backdoor; do
  python -m deltasleuth solo "$ZOO/$v" --device "$DEV" --first-tokens 12000 --out "$OUT/solo_$v.json" > "$OUT/solo_$v.txt" 2>/dev/null; echo "solo  $v exit=$?"
done
grep -H "^VERDICT" "$OUT"/*.txt
