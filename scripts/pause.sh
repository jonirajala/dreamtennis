#!/usr/bin/env bash
# Pause the training chain: the running update is finished and the state saved. Continue with scripts/chain.sh.
pkill -TERM -f "scripts/chain.sh" || true
pkill -TERM -f "scripts/(check|eval).py" || true
pkill -TERM -f "scripts/train.py" && echo "asked the training to pause" || echo "no training is running"
