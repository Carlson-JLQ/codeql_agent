#!/usr/bin/env bash
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh
conda activate code_check

PROJECT_ROOT="/root/codeql_agent"
SPEC_PATH="${1:-/root/codeql_agent/experiment/gjb8114/rule_codeql/jgb8114_single_rules.json}"
RULE_MAIN_TITLE="${2:-use-uncheck-pointer-after-malloc}"
shift $(( $# >= 2 ? 2 : $# ))

python -m ql_agentic.experiment_runner \
  "$SPEC_PATH" \
  --project-root "$PROJECT_ROOT" \
  --rule-main-title "$RULE_MAIN_TITLE" \
  --output-root runs/gjb8114 \
  --max-rounds 3 \
  --max-compile-fix-rounds 2 \
  --top-k 5 \
  "$@"
