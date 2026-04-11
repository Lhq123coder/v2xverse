#!/bin/bash
CUDA_VISIBLE_DEVICES=1 ./external_paths/carla_root/CarlaUE4.sh --world-port=40000  -prefer-nvidia

# -quality-level=Low -resx=800 -resy=600