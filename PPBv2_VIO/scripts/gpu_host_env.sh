# Source (do not execute) on a GPU workstation that runs MAC-VO without Docker:
#     source PPBv2_VIO/scripts/gpu_host_env.sh        (PPB_ROOT, default ~/ppbv2)
#
# Points run_bench.sh at the host layout scripts/gpu_host_setup.sh builds, which mirrors
# docker/Dockerfile.gpu:
#   $PPB_ROOT/PPBv2-1/PPBv2_VIO   this repository                   (container: /ppbv2_vio)
#   $PPB_ROOT/data                 datasets, models/macvo, runs/      (/data)
#   $PPB_ROOT/macvo                MAC-VO at the pinned commit        (/opt/vio/macvo)
#   $PPB_ROOT/venv-macvo           MAC-VO runtime                     (/opt/macvo-venv)
#   $PPB_ROOT/venv-tools           evaluation tools                   (/opt/vio-tools)
#   $PPB_ROOT/hf-hub               Hugging Face cache: the image-encoder initialization
#                                  MAC-VO's FlowFormer asks timm for at startup (its own
#                                  checkpoint overwrites it). Used offline.
#   $PPB_ROOT/venv-fusion          GTSAM 4.2 fusion bench             (/opt/fusion-venv)
#   $PPB_ROOT/vinsfusion_ws        VINS-Fusion runner workspace       (/opt/vio/vinsfusion_ws)
#                                  (scripts/build_vinsfusion.sh; needs /opt/ros/humble)
#   $PPB_ROOT/orbslam3_ws          ORB-SLAM3 runner workspace         (/opt/vio/orbslam3_ws)
#                                  (scripts/build_orbslam3.sh; needs /opt/ros/humble)

PPB_ROOT=${PPB_ROOT:-$HOME/ppbv2}
export PPB_ROOT
export VIO_REPO=$PPB_ROOT/PPBv2-1/PPBv2_VIO
export VIO_DATA=$PPB_ROOT/data
export VIO_TOOLS_PYTHON=$PPB_ROOT/venv-tools/bin/python
export VIO_VERSIONS=$PPB_ROOT/VERSIONS
export MACVO_PYTHON=$PPB_ROOT/venv-macvo/bin/python
export MACVO_ROOT=$PPB_ROOT/macvo
export HF_HUB_CACHE=$PPB_ROOT/hf-hub
export HF_HUB_OFFLINE=1
export VINSFUSION_WS=$PPB_ROOT/vinsfusion_ws
export ORBSLAM3_WS=$PPB_ROOT/orbslam3_ws
export FUSION_PYTHON=$PPB_ROOT/venv-fusion/bin/python
