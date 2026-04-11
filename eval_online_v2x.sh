#!/bin/bash

CUDA_VISIBLE_DEVICES=0 bash scripts/eval_driving_v2x.sh junLeftStraight 0 30000 codriving codriving_8_10 0
# CUDA_VISIBLE_DEVICES=0 bash scripts/eval_driving_v2x.sh junPedCrosswalk 0 30000 codriving codriving_8_10 0

# CUDA_VISIBLE_DEVICES=0 bash scripts/eval_driving_v2x.sh straightPedCrosslane 0 30000 codriving codriving_8_10 0
# CUDA_VISIBLE_DEVICES=0 bash scripts/eval_driving_v2x.sh junRamp 0 30000 codriving codriving_8_10 0