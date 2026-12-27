#!/bin/bash
# Pixel cells of the restarted frontier (v5 recipe, B-ref lr 2e-4, tau 25); see queues/pixel_frontier.py.
cd "$(dirname "$0")/.." || exit 1
flock runs/queue_logs/gpu.lock python queues/pixel_frontier.py || exit 1
touch runs/queue_logs/pixel_frontier.finished
