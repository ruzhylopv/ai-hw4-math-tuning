#!/bin/bash
# Submit a command as a GPU job (logged to $HW4_ROOT/usage_log.tsv automatically).
#
#   cluster/submit.sh "<purpose>" <command...>
#
# The command runs from cluster/, e.g.
#   JOB_TIME=00:20:00 cluster/submit.sh "smoke test" bash jobs/smoke.sh
#
# Optional settings: JOB_TIME (default 01:00:00), JOB_NAME (default hw4).
set -eo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

CLUSTER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$CLUSTER_DIR/env.sh"
mkdir -p "$HW4_LOGS" "$HW4_RUNS"

export RUN_PURPOSE=$1
# Compute nodes have no git, so record the commit here; sbatch passes the environment on to the job.
export RUN_COMMIT="$(git -C "$CLUSTER_DIR" rev-parse --short HEAD) ($(git -C "$CLUSTER_DIR" rev-parse --abbrev-ref HEAD))"
shift

cd "$CLUSTER_DIR"
name=${JOB_NAME:-hw4}
job_id=$(sbatch --parsable --time="${JOB_TIME:-01:00:00}" --job-name="$name" \
    --output="$HW4_LOGS/%x-%j.out" run.sbatch "$@")
echo "Submitted job $job_id"
echo "  watch:   make -C cluster watch JOB=$job_id   (waits in the queue, then follows the log)"
echo "  log:     $HW4_LOGS/$name-$job_id.out   (follow: tail -f <log>)"
echo "  outputs: $HW4_RUNS/$job_id/"
echo "  status:  squeue -j $job_id     cancel: scancel $job_id"
