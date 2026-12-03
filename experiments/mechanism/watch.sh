#!/bin/bash
# Watch the experiment-3 instances from a local machine and exit as soon as something needs attention, printing why:
#   LOST      an instance is gone (spot interruption, or anything else) without ALL_DONE in the bucket
#   ERROR     a host has new lines in ERRORS or SYNC_ERRORS
#   STALLED   a running instance made no progress (its EVENTS and current log.jsonl unchanged) for 40 minutes
#   MILESTONE every run named in MILESTONE (space-separated) has DONE or DIVERGED
#   FINISHED  every label has ALL_DONE in the bucket
# Usage: watch.sh STATEDIR LABEL...   (STATEDIR keeps the error counts already seen, so a restart does not re-report)
#        MILESTONE="s1_wd0.1_lr1.2e-3 ..." INTERVAL=600 watch.sh ...
# AWS_PROFILE and KEY (the EC2 key file) come from the environment, as in fleet.sh.
set -uo pipefail
export AWS_PROFILE=${AWS_PROFILE:?set AWS_PROFILE} AWS_REGION=us-east-1
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd); HF=$REPO/.venv/bin/hf
S=$1; shift; LABELS="$*"; mkdir -p $S
INTERVAL=${INTERVAL:-600}; MILESTONE=${MILESTONE:-}
B=${B:-marcoshernanz/wd-circuit-sparsity/mechanism}          # the bucket prefix the instances back up to (BUCKET of run.sh)
OPTS="-i ${KEY:?set KEY to your EC2 key file} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15"

bucket_has() { $HF buckets list $B/$1 2>/dev/null | grep -q "${B##*/}/$1\$"; }

while true; do
    finished=0
    for l in $LABELS; do
        ip=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=wd-mech-$l" "Name=instance-state-name,Values=pending,running" \
             --query 'Reservations[].Instances[].PublicIpAddress' --output text 2>/dev/null)
        if [ -z "$ip" ] || [ "$ip" = None ]; then
            if bucket_has hosts/$l/ALL_DONE; then finished=$((finished + 1)); continue; fi
            # the AWS call can fail transiently: confirm once more before calling it lost
            sleep 20
            ip=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=wd-mech-$l" "Name=instance-state-name,Values=pending,running" \
                 --query 'Reservations[].Instances[].PublicIpAddress' --output text 2>/dev/null)
            if [ -z "$ip" ] || [ "$ip" = None ]; then echo "LOST $l $(date -u '+%F %T')"; exit 0; fi
        fi
        out=$(ssh $OPTS ubuntu@$ip 'e=$(cat ~/host/ERRORS ~/host/SYNC_ERRORS 2>/dev/null | wc -l); c=$(grep " start " ~/host/EVENTS 2>/dev/null | tail -1 | awk "{print \$4}"); \
              p=$(stat -c %Y ~/host/EVENTS ~/host/score.out ~/host/pull.out ~/runs/$c/log.jsonl ~/setup.log 2>/dev/null | sort -n | tail -1); \
              echo "$e ${p:-0} $(date +%s) $([ -e ~/host/ALL_DONE ] && echo 1 || echo 0) $([ -e ~/SETUP_FAILED ] && echo 1 || echo 0)"' 2>/dev/null)
        [ -n "$out" ] || continue                         # unreachable this time: try again next round
        read -r errs prog now alldone setupfail <<< "$out"
        seen=$(cat $S/$l.errors 2>/dev/null || echo 0)
        if [ "$setupfail" = 1 ]; then echo "ERROR $l setup failed"; exit 0; fi
        if [ "$errs" -gt "$seen" ]; then
            echo $errs > $S/$l.errors
            echo "ERROR $l: $(ssh $OPTS ubuntu@$ip 'tail -n 3 ~/host/ERRORS ~/host/SYNC_ERRORS 2>/dev/null')"; exit 0
        fi
        if [ "$alldone" = 0 ] && [ $((now - prog)) -gt 2400 ]; then echo "STALLED $l: no progress for $(((now - prog) / 60)) minutes"; exit 0; fi
    done
    if [ -n "$LABELS" ] && [ $finished -eq $(echo $LABELS | wc -w) ]; then echo "FINISHED $(date -u '+%F %T')"; exit 0; fi
    if [ -n "$MILESTONE" ]; then
        all=1
        for r in $MILESTONE; do bucket_has runs/$r/DONE || bucket_has runs/$r/DIVERGED || { all=0; break; }; done
        if [ $all = 1 ]; then echo "MILESTONE $(date -u '+%F %T'): $MILESTONE"; exit 0; fi
    fi
    echo "$(date -u '+%F %T') ok" > $S/last
    sleep $INTERVAL
done
