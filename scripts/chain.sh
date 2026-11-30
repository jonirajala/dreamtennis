#!/usr/bin/env bash
# Train a run through all phases, or continue it where it stopped: scripts/chain.sh <run> <pack>
# Finished phases are skipped and an interrupted one resumes from its saved state. scripts/pause.sh pauses it.
# The tokenizer, dynamics and agent phases train until their held-out loss stops falling (the numbers are upper
# limits); the agent is evaluated in the game after imitation and again after imagination training.
set -e
cd "$(dirname "$0")/.."
run=$1 pack=$2
dir=${DREAMTENNIS_DATA:-/data/dreamtennis}/runs/$run

phase() {  # phase <name> <steps> [--until-flat]
    [ -f "$dir/$1.pt" ] && return 0
    ./run python scripts/train.py "$1" --run "$run" --pack "$pack" --steps "$2" $3 --resume
    ./run python scripts/check.py --run "$run" --pack "$pack"
}

phase tokenizer 200000 --until-flat
phase dynamics 600000 --until-flat
phase agent 200000 --until-flat
if [ ! -f "checks/eval_${run}_imitation.json" ]; then
    ./run python scripts/eval.py --run "$run" --points 200
    cp "checks/eval_$run.mp4" "checks/eval_${run}_imitation.mp4"
    cp "checks/eval_$run.json" "checks/eval_${run}_imitation.json"
fi
phase imagination 6000
./run python scripts/eval.py --run "$run" --points 200
echo CHAIN DONE
