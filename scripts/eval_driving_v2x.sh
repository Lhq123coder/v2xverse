#!/bin/bash

# $1, scenario type
# $2, route id
# $3, Carla port
# $4, exp_name
# $5, agent config
# $6, scenario config

export CARLA_ROOT=/home/gzhu/code/carla
export LEADERBOARD_ROOT=simulation/leaderboard
export SCENARIO_RUNNER_ROOT=simulation/scenario_runner
export DATA_ROOT=external_paths/data_root
export SAVE_DIR=results

export CARLA_SERVER=${CARLA_ROOT}/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:${LEADERBOARD_ROOT}
export PYTHONPATH=$PYTHONPATH:${LEADERBOARD_ROOT}/team_code
export PYTHONPATH=$PYTHONPATH:${SCENARIO_RUNNER_ROOT}

export CHALLENGE_TRACK_CODENAME=SENSORS
export PORT=${3:-40000} # IMPORTANT: same as the carla server port
export TM_PORT=`expr $PORT + 5` # port for traffic manager, required when spawning multiple servers/clients
export DEBUG_CHALLENGE=1
export TRAFFIC_SEED=2000
export CARLA_SEED=2000
export REPETITIONS=1 # multiple evaluation runs

export ROUTES=${LEADERBOARD_ROOT}/data/v2x_routes/${1:-juncsame}.xml
export SCENARIOS_JSON=${LEADERBOARD_ROOT}/data/scenarios/${1:-juncsame}/${1:-juncsame}_${2:-0}.json

export SCENARIOS=${LEADERBOARD_ROOT}/data/scenarios/no_scenarios.json

export SCENARIOS_PARAMETER=${LEADERBOARD_ROOT}/leaderboard/scenarios/scenario_parameter_$6.yaml
export RESULT_ROOT=${SAVE_DIR}/results_driving_${4:-debug}
export EVAL_SETTING=v2x_final/${1:-juncsame}/${1:-juncsame}_${2:-0}
export CHECKPOINT_ENDPOINT=${RESULT_ROOT}/${EVAL_SETTING}/results.json
# path to save the result json file
export SAVE_PATH=${RESULT_ROOT}/image/${EVAL_SETTING}
# path to save the images.

export TEAM_AGENT=simulation/leaderboard/team_code/pnp_agent_e2e.py
# V2X agent with BEV input to indicate the drivable area.
export TEAM_CONFIG=simulation/leaderboard/team_code/agent_config/pnp_config_$5.yaml
# model config file!

export RESUME=0
export EGO_NUM=1
export SKIP_EXISTED=0

mkdir -p $SAVE_PATH
mkdir -p ${RESULT_ROOT}/${EVAL_SETTING}


python ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_v2x.py \
--scenarios=${SCENARIOS}  \
--scenario_parameter=${SCENARIOS_PARAMETER}  \
--scenarios_v2x=${SCENARIOS_JSON} \
--routes=${ROUTES} \
--repetitions=${REPETITIONS} \
--track=${CHALLENGE_TRACK_CODENAME} \
--checkpoint=${CHECKPOINT_ENDPOINT} \
--agent=${TEAM_AGENT} \
--agent-config=${TEAM_CONFIG} \
--debug=${DEBUG_CHALLENGE} \
--record=${RECORD_PATH} \
--resume=${RESUME} \
--port=${PORT} \
--trafficManagerPort=${TM_PORT} \
--carlaProviderSeed=${CARLA_SEED} \
--trafficManagerSeed=${TRAFFIC_SEED} \
--ego-num=${EGO_NUM} \
--timeout 600 \
--skip_existed=${SKIP_EXISTED}
