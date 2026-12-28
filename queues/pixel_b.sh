#!/bin/bash
# Pixel B (768) cell of the restarted frontier, held out to test the frozen pixel forecast; see queues/pixel_frontier.py.
cd "$(dirname "$0")/.." || exit 1
flock runs/queue_logs/gpu.lock python queues/pixel_frontier.py 768 || exit 1
touch runs/queue_logs/pixel_b.finished
