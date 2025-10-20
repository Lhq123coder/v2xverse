#!/bin/bash

CUDA_VISIBLE_DEVICES=1 bash scripts/eval_driving_v2x.sh juncsameshort 0 40000 single single_10_10 0
# CUDA_VISIBLE_DEVICES=1 bash scripts/eval_driving_v2x_expert.sh juncsame 0 40000 single single_10_10 0
# CUDA_VISIBLE_DEVICES=1 bash scripts/eval_expert.sh juncsame 0 40000 single single_10_10 0
# CUDA_VISIBLE_DEVICES=1 bash scripts/eval_driving_v2x.sh lanechange 0 40000 codriving codriving_8_10 0
# CUDA_VISIBLE_DEVICES=1 bash scripts/eval_driving_v2x.sh parkingexit 0 40000 codriving codriving_8_10 0
# CUDA_VISIBLE_DEVICES=1 bash scripts/eval_driving_v2x.sh onramp 0 40000 codriving codriving_8_10 0
# CUDA_VISIBLE_DEVICES=1 bash scripts/eval_driving_v2x.sh parkingexit 500 40000 codriving codriving_8_10 1