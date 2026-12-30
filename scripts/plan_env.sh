# source scripts/plan_env.sh <placement .genrs> <layer table .json>
# source scripts/plan_env.sh <leader placement .genrs> <normal placement .genrs> <layer table .json>
# The switches and files of an economy net with the layer-plan and swap inputs ("lay" / "swap" in its .json), for matches: sh_env, formal_test.sh.
# Source it after env.sh, whose defaults it takes as "$ECON_GEN_RS" "$LAYER_TAB". formal_test.sh sources it by itself for such a net, unless it was sourced
# before. A net without those inputs does not need it.
# The same list as engine/src/prepfin.rs INPUTS and SWITCHES (engine/tests/prep_state.rs compares them).
export SH_MAP_FEAT=1 ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1
export SH_POOL_FEAT=1 ECON_LAYER_FULL=1 ECON_SWAP=8:8:3 ECON_LAYOUT_CHOICE=5:0 ECON_LAYOUT_PLACE=1 ECON_LAYOUT_BOSS=1
export ECON_LAYER_SOLVE=1 ECON_PREP_SIM=1 ECON_FACE_GEAR=1 ECON_NO_LINK=1
[ $# = 2 ] && set -- "$1" "$1" "$2"   # one placement model for the leader rounds and the normal rounds
if [ -f "${1:-}" ] && [ -f "${2:-}" ] && [ -f "${3:-}" ]; then
  GENRS=$(realpath "$1"); ECON_GEN_RS_NORMAL=$(realpath "$2"); ECON_STAKE_TAB=$(realpath "$3"); export GENRS ECON_GEN_RS=$GENRS ECON_GEN_RS_NORMAL ECON_STAKE_TAB
else echo "plan_env.sh: needs the placement model (or two: leader rounds, normal rounds) and the layer table" >&2; return 1 2>/dev/null || exit 1; fi
