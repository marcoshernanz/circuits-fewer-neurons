#!/bin/bash
# Launch and look after the experiment-3 instances from a local machine (bash 3.2 is enough).
#
#   fleet.sh launch LABEL ZONE [JOBS]   start a spot g7e.4xlarge in us-east-1 ZONE (b, c or d) named wd-mech-LABEL, copy
#                                       the repo, the HF token and the job list (default jobs/LABEL.txt), then run
#                                       setup.sh and run.sh in the background; prints the instance ID and IP
#   fleet.sh list                       instances of this experiment that are not terminated: label, ID, zone, state, IP
#   fleet.sh status                     per running instance: training job and step, last event, errors
#   fleet.sh append LABEL "JOB LINE"    add a job to an instance that is still training, and to its local job file
#   fleet.sh insert LABEL NAME "LINE"   the same, but before job NAME (run.sh takes the first unfinished line)
#   fleet.sh ssh LABEL [COMMAND]        open a shell, or run COMMAND, on the instance
#
# Instances are found by their Name tag, so nothing is kept locally. The account settings come from the environment:
# AWS_PROFILE, KEY (the EC2 key file), KEY_NAME (the name of its key pair), SG (a security group that allows SSH from
# your IP only) and SUBNET_B, SUBNET_C, SUBNET_D (subnets in us-east-1b, c and d). launch copies your Hugging Face token
# (~/.cache/huggingface/token) to the instance, because run.sh writes to a bucket.
# ENV=VAR=VALUE... before launch passes extra variables to run.sh (for example BUCKET=... SHUTDOWN=0 for a test).
set -uo pipefail
export AWS_PROFILE=${AWS_PROFILE:?set AWS_PROFILE} AWS_REGION=us-east-1
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
KEY=${KEY:?set KEY to your EC2 key file}; KEY_NAME=${KEY_NAME:?set KEY_NAME to the name of its key pair}; SG=${SG:?set SG to a security group}
AMI=${AMI:-ami-06d20c922ee616e37}   # Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) in us-east-1, as in the seed experiment
# instances are short-lived and their IPs get reused, so their host keys are not recorded
OPTS="-i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
SSH="ssh $OPTS -o ServerAliveInterval=30"; SCP="scp -q $OPTS"

subnet() {
    case $1 in
        b) echo ${SUBNET_B:?set SUBNET_B} ;; c) echo ${SUBNET_C:?set SUBNET_C} ;; d) echo ${SUBNET_D:?set SUBNET_D} ;;
        *) echo "zone must be b, c or d" >&2; exit 2 ;;
    esac
}

ip_of() {
    aws ec2 describe-instances --filters "Name=tag:Name,Values=wd-mech-$1" "Name=instance-state-name,Values=running" \
        --query 'Reservations[].Instances[].PublicIpAddress' --output text
}

case ${1:-} in
launch)
    LABEL=$2; ZONE=$3; JOBS=${4:-$HERE/jobs/$LABEL.txt}
    [ -f "$JOBS" ] || { echo "no job file $JOBS"; exit 2; }
    [ -z "$(ip_of $LABEL)" ] || { echo "wd-mech-$LABEL is already running"; exit 2; }
    SUBNET=$(subnet $ZONE) || exit 2
    ID=$(aws ec2 run-instances --image-id $AMI --instance-type g7e.4xlarge --key-name $KEY_NAME \
        --security-group-ids $SG --subnet-id $SUBNET \
        --instance-market-options 'MarketType=spot,SpotOptions={MaxPrice=2.5}' \
        --instance-initiated-shutdown-behavior terminate \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=300,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=wd-mech-$LABEL},{Key=Project,Value=wd-circuit-sparsity}]" \
        --query 'Instances[0].InstanceId' --output text) || exit 1
    echo "$LABEL: $ID launched in us-east-1$ZONE"
    aws ec2 wait instance-running --instance-ids $ID || exit 1
    IP=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    for i in $(seq 1 40); do $SSH ubuntu@$IP true 2>/dev/null && break; sleep 10; done
    rsync -az -e "$SSH" --exclude .venv --exclude .git --exclude checkpoints --exclude '__pycache__' $REPO/ ubuntu@$IP:repo/ || exit 1
    $SSH ubuntu@$IP 'mkdir -p ~/.cache/huggingface' && $SCP ~/.cache/huggingface/token ubuntu@$IP:.cache/huggingface/token || exit 1
    $SCP "$JOBS" ubuntu@$IP:jobs.txt || exit 1
    $SSH ubuntu@$IP "cd ~/repo; setsid nohup bash -c 'bash experiments/pilot/setup.sh > ~/setup.log 2>&1 && HOST=$LABEL ${ENV:-} bash experiments/mechanism/run.sh > ~/run.log 2>&1 || touch ~/SETUP_FAILED' > /dev/null 2>&1 < /dev/null &" || exit 1
    echo "$LABEL: $ID $IP set up and started"
    ;;
list)
    aws ec2 describe-instances --filters 'Name=tag:Project,Values=wd-circuit-sparsity' \
        'Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down' \
        --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,Placement.AvailabilityZone,State.Name,PublicIpAddress,LaunchTime]' \
        --output text | sort
    ;;
status)
    aws ec2 describe-instances --filters 'Name=tag:Project,Values=wd-circuit-sparsity' 'Name=instance-state-name,Values=running' \
        --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,PublicIpAddress]' --output text | sort |
    while read -r name ip; do
        echo "== ${name#wd-mech-} ($ip)"
        $SSH ubuntu@$ip 'bash -s' <<'REMOTE' 2>/dev/null || echo "   unreachable"
[ -e ~/SETUP_FAILED ] && echo "   SETUP FAILED: $(tail -2 ~/setup.log)"
[ -e ~/host/EVENTS ] || { echo "   setting up: $(tail -1 ~/setup.log 2>/dev/null)"; exit 0; }
cur=$(grep ' start ' ~/host/EVENTS | tail -1 | awk '{print $4}')
if [ -n "$cur" ] && [ ! -e ~/runs/$cur/DONE ] && [ -e ~/runs/$cur/log.jsonl ]; then
    tail -1 ~/runs/$cur/log.jsonl | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print(f'   training $(echo $cur): step {r[\"step\"]}, loss {r[\"loss\"]:.3f}, lr {r[\"lr\"]:.2e}, {r[\"tok_s\"]/1e3:.0f}k tok/s')"
fi
echo "   jobs done: $(ls -d ~/runs/*/DONE 2>/dev/null | wc -l) of $(grep -cv '^\s*\(#\|$\)' ~/jobs.txt)"
echo "   last event: $(tail -1 ~/host/EVENTS)"
for f in ERRORS SYNC_ERRORS; do [ -s ~/host/$f ] && echo "   $f ($(wc -l < ~/host/$f)): $(tail -1 ~/host/$f)"; done
for f in TRAINING_DONE SCORING_DONE ALL_DONE; do [ -e ~/host/$f ] && echo "   $f"; done
true
REMOTE
    done
    ;;
append)
    LABEL=$2; LINE=$3; IP=$(ip_of $LABEL)
    [ -n "$IP" ] || { echo "wd-mech-$LABEL is not running"; exit 1; }
    $SSH ubuntu@$IP '[ ! -e ~/host/TRAINING_DONE ]' || { echo "$LABEL has finished training; launch a new instance instead"; exit 1; }
    $SSH ubuntu@$IP "echo '$LINE' >> ~/jobs.txt" && echo "$LINE" >> $HERE/jobs/$LABEL.txt && echo "appended to $LABEL"
    ;;
insert)
    # put a job before the job named BEFORE (run.sh takes the first unfinished line, so this sets its priority)
    LABEL=$2; BEFORE=$3; LINE=$4; IP=$(ip_of $LABEL)
    [ -n "$IP" ] || { echo "wd-mech-$LABEL is not running"; exit 1; }
    case "$LINE$BEFORE" in *\'*) echo "no single quotes in jobs"; exit 2 ;; esac
    AWK='$1 == b && !d { print l; d = 1 } { print } END { if (!d) exit 3 }'
    $SSH ubuntu@$IP '[ ! -e ~/host/TRAINING_DONE ]' || { echo "$LABEL has finished training; launch a new instance instead"; exit 1; }
    $SSH ubuntu@$IP "awk -v b='$BEFORE' -v l='$LINE' '$AWK' ~/jobs.txt > ~/jobs.tmp && mv ~/jobs.tmp ~/jobs.txt" \
        || { echo "no job $BEFORE on $LABEL; nothing changed"; exit 1; }
    awk -v b="$BEFORE" -v l="$LINE" "$AWK" $HERE/jobs/$LABEL.txt > $HERE/jobs/$LABEL.tmp && mv $HERE/jobs/$LABEL.tmp $HERE/jobs/$LABEL.txt
    echo "inserted into $LABEL before $BEFORE"
    ;;
ssh)
    LABEL=$2; shift 2; IP=$(ip_of $LABEL)
    [ -n "$IP" ] || { echo "wd-mech-$LABEL is not running"; exit 1; }
    $SSH ubuntu@$IP "$@"
    ;;
*)
    sed -n '2,17p' "$0"; exit 2 ;;
esac
