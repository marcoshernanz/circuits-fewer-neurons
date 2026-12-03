#!/bin/bash
# From a local machine: start one spot g7e.4xlarge named wd-public in us-east-1 ZONE (b, c or d), copy the repo and the HF
# token, and start run.sh there. The instance terminates itself when run.sh ends, or after 8 hours.
#   launch.sh ZONE      launch.sh status      launch.sh ssh [COMMAND]
# Another experiment's script runs with RUN=experiments/measure/run.sh, on an instance named by NAME (wd-measure).
# TYPE=g6e.4xlarge (an L40S, 48 GB) when there is no spot capacity for the g7e.
# The account settings come from the environment, as in experiments/mechanism/fleet.sh: AWS_PROFILE, KEY, KEY_NAME, SG and
# SUBNET_B, SUBNET_C, SUBNET_D. The security group should allow SSH from your IP only.
set -uo pipefail
export AWS_PROFILE=${AWS_PROFILE:?set AWS_PROFILE} AWS_REGION=us-east-1
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
NAME=${NAME:-wd-public}; RUN=${RUN:-experiments/public/run.sh}; TYPE=${TYPE:-g7e.4xlarge}
KEY=${KEY:?set KEY to your EC2 key file}; KEY_NAME=${KEY_NAME:?set KEY_NAME to the name of its key pair}; SG=${SG:?set SG to a security group}
AMI=${AMI:-ami-06d20c922ee616e37}   # Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) in us-east-1
OPTS="-i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
SSH="ssh $OPTS -o ServerAliveInterval=30"; SCP="scp -q $OPTS"
ip() { aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" 'Name=instance-state-name,Values=running' \
           --query 'Reservations[].Instances[].PublicIpAddress' --output text; }
case ${1:-} in
b|c|d)
    case $1 in b) SUBNET=${SUBNET_B:?set SUBNET_B} ;; c) SUBNET=${SUBNET_C:?set SUBNET_C} ;; d) SUBNET=${SUBNET_D:?set SUBNET_D} ;; esac
    [ -z "$(ip)" ] || { echo "$NAME is already running"; exit 2; }
    ID=$(aws ec2 run-instances --image-id $AMI --instance-type $TYPE --key-name $KEY_NAME \
        --security-group-ids $SG --subnet-id $SUBNET \
        --instance-market-options 'MarketType=spot,SpotOptions={MaxPrice=2.5}' \
        --instance-initiated-shutdown-behavior terminate \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=Project,Value=wd-circuit-sparsity}]" \
        --query 'Instances[0].InstanceId' --output text) || exit 1
    echo "$ID launched in us-east-1$1"
    aws ec2 wait instance-running --instance-ids $ID || exit 1
    IP=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    for i in $(seq 1 40); do $SSH ubuntu@$IP true 2>/dev/null && break; sleep 10; done
    rsync -az -e "$SSH" --exclude .venv --exclude .git --exclude checkpoints --exclude '__pycache__' $REPO/ ubuntu@$IP:repo/ || exit 1
    $SSH ubuntu@$IP 'mkdir -p ~/.cache/huggingface' && $SCP ~/.cache/huggingface/token ubuntu@$IP:.cache/huggingface/token || exit 1
    $SSH ubuntu@$IP "cd ~/repo; setsid nohup bash $RUN > ~/run.log 2>&1 < /dev/null &" || exit 1
    echo "$ID $IP started"
    ;;
status)
    IP=$(ip); [ -n "$IP" ] || { echo "$NAME is not running"; exit 0; }
    $SSH ubuntu@$IP 'cat ~/EVENTS 2>/dev/null; echo "scored: $(ls ~/repo/'$(dirname $RUN)'/results/*.json 2>/dev/null | wc -l) files, $(cat ~/worker*.log ~/last.log 2>/dev/null | grep -c "\"key\"") units, $(cat ~/worker*.log ~/last.log 2>/dev/null | grep -c "\"loss\"") models finished"; for f in ERRORS SYNC_ERRORS; do [ -s ~/$f ] && echo "$f: $(cat ~/$f | tr "\n" ";")"; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; uptime'
    ;;
ssh)
    shift; IP=$(ip); [ -n "$IP" ] || { echo "$NAME is not running"; exit 1; }
    $SSH ubuntu@$IP "$@"
    ;;
*) sed -n '2,8p' "$0"; exit 2 ;;
esac
