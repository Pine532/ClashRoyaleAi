#!/bin/bash
# On the Mac: the AWS side of the cloud run, on a GPU spot instance (g6.8xlarge). Needs the AWS CLI v2,
# signed in as the IAM user with tools/cloud/iam_user_policy.json attached.
#
#   aws_setup.sh pick-region               FREE, read-only: live spot prices in CANDIDATE_REGIONS (last 24 h),
#                                          the cheaper region saved to ~/.clash-cloud. Run before init.
#   aws_setup.sh init                      FREE: bucket, alert topic (+ your email, typed, never stored),
#                                          security group (no inbound), launch template (Deep Learning GPU
#                                          image), Auto Scaling group at 0 with a spot price ceiling,
#                                          heartbeat alarm, budget alerts. The IAM role is yours to create
#                                          once in the console; init only checks it.
#   aws_setup.sh upload                    the paused run to S3 (pack_state.sh; storage: cents)
#   aws_setup.sh bench --i-accept-costs    COSTS MONEY: one spot g6.8xlarge in the cheapest zone for the
#                                          benchmark; it terminates itself when done (hard stop at 3 h)
#   aws_setup.sh train --i-accept-costs    COSTS MONEY: the group to 1 until `pause` or the runtime cap
#                                          (RUNTIME_LIMIT_HOURS, also scheduled AWS-side as a backstop)
#   aws_setup.sh pause                     clean pause on the instance, then the group to 0
#   aws_setup.sh status                    instance, last sync, runtime used, newest benchmark rows
#   aws_setup.sh fetch                     bring the paused run back to this Mac (asks first)
#
# Spot interruptions need nothing from you: the instance pauses itself on the two-minute
# notice, the group launches a replacement, and that one resumes from S3 (bootstrap.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/cloud.conf"
CFG="$HOME/.clash-cloud"
[ -f "$CFG" ] && . "$CFG"
export AWS_DEFAULT_REGION="$REGION"
ASG="$NAME-asg"; LT="$NAME-lt"; ROLE="$NAME-role"; SGN="$NAME-sg"; ALARM="$NAME-heartbeat"; CAP="$NAME-runtime-cap"
cmd="${1:-}"; shift || true
need_ok() { [ "${1:-}" = --i-accept-costs ] || { echo "this starts billable EC2 time: rerun with --i-accept-costs"; exit 1; }; }
userdata() {   # $1 = train|bench; plain text (run-instances encodes it, the launch template takes base64)
    cat <<EOF
#!/bin/bash
cat > /etc/clash-cloud.env <<EOT
BUCKET=$BUCKET
REGION=$REGION
TOPIC_ARN=$TOPIC_ARN
ASG=$ASG
EXPECT_GPU=1
EOT
apt-get update -q && apt-get install -yq unzip curl jq
command -v aws >/dev/null || { curl -sSL "https://awscli.amazonaws.com/awscli-exe-linux-\$(uname -m).zip" -o /tmp/awscli.zip \
    && unzip -q /tmp/awscli.zip -d /tmp && /tmp/aws/install; }
mkdir -p /opt/clash && aws s3 sync s3://$BUCKET/cloud /opt/clash --region $REGION && chmod +x /opt/clash/*.sh
/opt/clash/bootstrap.sh $1
EOF
}
# spot_prices REGION: one "zone average_24h latest" line per zone, for the benchmark's instance type.
spot_prices() {
    aws ec2 describe-spot-price-history --region "$1" --instance-types "$BENCH_INSTANCE_TYPE" \
        --product-descriptions "Linux/UNIX" \
        --start-time "$(python3 -c 'import datetime as d; print((d.datetime.now(d.timezone.utc) - d.timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S"))')" \
        --output json | python3 -c '
import json, sys, collections
rows = json.load(sys.stdin)["SpotPriceHistory"]
by = collections.defaultdict(list)
for r in rows:
    by[r["AvailabilityZone"]].append((r["Timestamp"], float(r["SpotPrice"])))
for az, v in sorted(by.items()):
    v.sort()
    print(az, f"{sum(p for _, p in v) / len(v):.4f}", f"{v[-1][1]:.4f}")'
}

case "$cmd" in
pick-region)
    best=""; best_p=999
    for r in $CANDIDATE_REGIONS; do
        echo "== $r ($BENCH_INSTANCE_TYPE spot, last 24 h: zone, average, latest)"
        spot_prices "$r" | tee "/tmp/clash_spot_$r.txt"
        p=$(sort -k2 -n "/tmp/clash_spot_$r.txt" | head -1 | awk '{print $2}')
        [ -n "$p" ] && python3 -c "import sys; sys.exit(0 if $p < $best_p else 1)" && { best=$r; best_p=$p; }
    done
    [ -n "$best" ] || { echo "no spot prices found"; exit 1; }
    echo "cheapest: $best (best zone averaged \$$best_p/h over 24 h; ceiling \$$SPOT_MAX_PRICE/h)"
    touch "$CFG"; grep -v '^REGION=' "$CFG" > "$CFG.tmp" || true; echo "REGION=$best" >> "$CFG.tmp"; mv "$CFG.tmp" "$CFG"
    echo "saved REGION=$best to $CFG (run init after this; its resources live in that region)" ;;
init)
    ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
    BUCKET="${BUCKET:-$NAME-$(openssl rand -hex 4)}"
    if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
        if [ "$REGION" = us-east-1 ]; then aws s3api create-bucket --bucket "$BUCKET" >/dev/null
        else aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null; fi
    fi
    aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
        BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
    aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration \
        '{"Rules":[{"ID":"old-versions","Status":"Enabled","Filter":{},"NoncurrentVersionExpiration":{"NoncurrentDays":3},"AbortIncompleteMultipartUpload":{"DaysAfterInitiation":2}}]}'
    TOPIC_ARN=$(aws sns create-topic --name "$NAME-alerts" --query TopicArn --output text)
    read -r -p "Email address for alerts (used only for this subscription, not saved): " EMAIL
    aws sns subscribe --topic-arn "$TOPIC_ARN" --protocol email --notification-endpoint "$EMAIL" >/dev/null
    echo "Confirm the subscription from the email AWS just sent."
    # The instance role is made once by you in the console (the plan, "The instance role"), so this IAM
    # user needs no IAM write at all: only PassRole on that one role (tools/cloud/iam_user_policy.json).
    if ! aws iam get-instance-profile --instance-profile-name "$ROLE" --query 'InstanceProfile.Roles[0].RoleName' \
            --output text 2>/dev/null | grep -qx "$ROLE"; then
        echo "The instance role $ROLE (with its instance profile) is missing. Create it once in the IAM console:"
        echo "docs/design/plans/2026-12-06-aws-spot-training.md, section 'The instance role'."; exit 1
    fi
    VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text | tr '\t' ',')
    SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SGN" Name=vpc-id,Values="$VPC" --query 'SecurityGroups[0].GroupId' --output text)
    [ "$SG" != None ] || SG=$(aws ec2 create-security-group --group-name "$SGN" --description "clash training: no inbound" --vpc-id "$VPC" --query GroupId --output text)
    # AWS's newest Deep Learning Base GPU image (Ubuntu, NVIDIA driver installed), by an EC2 call.
    read -r AMI ROOTDEV AMINAME < <(aws ec2 describe-images --owners amazon --filters "Name=name,Values=$AMI_NAME_PATTERN" \
        "Name=architecture,Values=$ARCH" "Name=state,Values=available" \
        --query 'sort_by(Images,&CreationDate)[-1].[ImageId,RootDeviceName,Name]' --output text)
    [ -n "$AMI" ] && [ "$AMI" != None ] || { echo "no image matches '$AMI_NAME_PATTERN' ($ARCH) in $REGION"; exit 1; }
    echo "image: $AMINAME ($AMI)"
    cat > "$CFG" <<EOF
BUCKET=$BUCKET
REGION=$REGION
TOPIC_ARN=$TOPIC_ARN
EOF
    sleep 10   # IAM is eventually consistent
    LTDATA="{\"ImageId\":\"$AMI\",\"IamInstanceProfile\":{\"Name\":\"$ROLE\"},\"SecurityGroupIds\":[\"$SG\"],
 \"MetadataOptions\":{\"HttpTokens\":\"required\"},\"UserData\":\"$(userdata train | base64 | tr -d '\n')\",
 \"BlockDeviceMappings\":[{\"DeviceName\":\"$ROOTDEV\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}],
 \"TagSpecifications\":[{\"ResourceType\":\"instance\",\"Tags\":[{\"Key\":\"Name\",\"Value\":\"$NAME\"}]}]}"
    if aws ec2 describe-launch-templates --launch-template-names "$LT" >/dev/null 2>&1; then
        aws ec2 create-launch-template-version --launch-template-name "$LT" --launch-template-data "$LTDATA" >/dev/null
        aws ec2 modify-launch-template --launch-template-name "$LT" --default-version '$Latest' >/dev/null
    else
        aws ec2 create-launch-template --launch-template-name "$LT" --launch-template-data "$LTDATA" >/dev/null
    fi
    OVR=$(for t in $TRAIN_INSTANCE_TYPES; do printf '{"InstanceType":"%s"},' "$t"; done | sed 's/,$//')
    # Spot only, the zone AWS judges cheapest and most available, never above SPOT_MAX_PRICE.
    MIP="{\"LaunchTemplate\":{\"LaunchTemplateSpecification\":{\"LaunchTemplateName\":\"$LT\",\"Version\":\"\$Latest\"},\"Overrides\":[$OVR]},
 \"InstancesDistribution\":{\"OnDemandBaseCapacity\":0,\"OnDemandPercentageAboveBaseCapacity\":0,
 \"SpotAllocationStrategy\":\"price-capacity-optimized\",\"SpotMaxPrice\":\"$SPOT_MAX_PRICE\"}}"
    if [ "$(aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$ASG" --query 'length(AutoScalingGroups)')" = 0 ]; then
        aws autoscaling create-auto-scaling-group --auto-scaling-group-name "$ASG" --min-size 0 --max-size 1 \
            --desired-capacity 0 --vpc-zone-identifier "$SUBNETS" --mixed-instances-policy "$MIP"
    else
        aws autoscaling update-auto-scaling-group --auto-scaling-group-name "$ASG" --mixed-instances-policy "$MIP"
    fi
    aws cloudwatch put-metric-alarm --alarm-name "$ALARM" --namespace Clash --metric-name Heartbeat \
        --statistic SampleCount --period 600 --evaluation-periods 3 --threshold 1 --comparison-operator LessThanThreshold \
        --treat-missing-data breaching --alarm-actions "$TOPIC_ARN" --alarm-description "No sync from the training instance for 30 min"
    aws cloudwatch disable-alarm-actions --alarm-names "$ALARM"
    aws budgets create-budget --account-id "$ACCOUNT" --budget "{\"BudgetName\":\"$NAME\",\"BudgetLimit\":{\"Amount\":\"$CREDITS_USD\",\"Unit\":\"USD\"},
 \"TimeUnit\":\"ANNUALLY\",\"BudgetType\":\"COST\",\"CostTypes\":{\"IncludeCredit\":false,\"IncludeRefund\":false}}" \
        --notifications-with-subscribers "$(for p in 20 50 80; do printf '{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":%s,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"%s"}]},' $p "$EMAIL"; done | sed 's/,$//; s/^/[/; s/$/]/')" \
        2>/dev/null || echo "(budget alerts: already there, or add them in Billing > Budgets)"
    echo "init done in $REGION: bucket $BUCKET, group $ASG at 0 instances. Nothing is running and nothing is billed per hour."
    ;;
upload)
    "$HERE/pack_state.sh" "$@" ;;
bench)
    need_ok "${1:-}"
    # The cheapest zone right now, and the default subnet there.
    read -r AZ PRICE < <(spot_prices "$REGION" | sort -k3 -n | head -1 | awk '{print $1, $3}')
    VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    SUBNET=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=availability-zone,Values="$AZ" \
        Name=default-for-az,Values=true --query 'Subnets[0].SubnetId' --output text)
    echo "benchmark in $AZ (spot \$$PRICE/h now, ceiling \$$SPOT_MAX_PRICE/h)"
    IID=$(aws ec2 run-instances --launch-template LaunchTemplateName="$LT" --instance-type "$BENCH_INSTANCE_TYPE" \
        --subnet-id "$SUBNET" --instance-initiated-shutdown-behavior terminate --user-data "$(userdata bench)" \
        --instance-market-options "MarketType=spot,SpotOptions={MaxPrice=$SPOT_MAX_PRICE,SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}" \
        --query 'Instances[0].InstanceId' --output text)
    echo "benchmark instance $IID: setup about 35 min, then about 55 min; results by email and in s3://$BUCKET/results/" ;;
train)
    need_ok "${1:-}"
    USED=$(aws s3 cp --only-show-errors "s3://$BUCKET/state/RUNTIME.json" - 2>/dev/null | jq -r '.total_s // 0' || echo 0)
    LEFT=$(( RUNTIME_LIMIT_HOURS * 3600 - ${USED%.*} ))
    [ "$LEFT" -gt 600 ] || { echo "refusing: the runtime cap is used up ($(( ${USED%.*} / 3600 )) h of $RUNTIME_LIMIT_HOURS h)"; exit 1; }
    STOP_AT=$(python3 -c "import datetime as d; print((d.datetime.now(d.timezone.utc) + d.timedelta(seconds=$LEFT)).strftime('%Y-%m-%dT%H:%M:%SZ'))")
    # The AWS-side backstop: the group goes to 0 (and may not grow) when the runtime left would be used up even
    # if the instance ran without a break. On the instance, spot_guard.sh stops at the exact runtime.
    aws autoscaling put-scheduled-update-group-action --auto-scaling-group-name "$ASG" --scheduled-action-name "$CAP" \
        --start-time "$STOP_AT" --min-size 0 --max-size 0 --desired-capacity 0
    aws autoscaling update-auto-scaling-group --auto-scaling-group-name "$ASG" --max-size 1 --desired-capacity 1
    aws cloudwatch enable-alarm-actions --alarm-names "$ALARM"
    echo "training instance requested; runtime used $(( ${USED%.*} / 3600 )) h of $RUNTIME_LIMIT_HOURS h; scheduled stop $STOP_AT"
    echo "an email arrives when it has resumed (about 35 min)" ;;
pause)
    IID=$(aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$ASG" --query 'AutoScalingGroups[0].Instances[0].InstanceId' --output text)
    if [ "$IID" != None ]; then
        CID=$(aws ssm send-command --instance-ids "$IID" --document-name AWS-RunShellScript \
            --parameters 'commands=["/opt/clash/pause.sh \"paused from the Mac\""]' --query Command.CommandId --output text)
        aws ssm wait command-executed --command-id "$CID" --instance-id "$IID" || true
    fi
    aws cloudwatch disable-alarm-actions --alarm-names "$ALARM"
    aws autoscaling set-desired-capacity --auto-scaling-group-name "$ASG" --desired-capacity 0
    echo "paused and scaled to 0 (billing stops when the instance has terminated)" ;;
status)
    aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$ASG" \
        --query 'AutoScalingGroups[0].{desired:DesiredCapacity,max:MaxSize,instances:Instances[].[InstanceId,InstanceType,AvailabilityZone,LifecycleState]}' --output json
    aws s3 cp --only-show-errors "s3://$BUCKET/state/MANIFEST.json" - | jq '{episode, updates, trained_h: (.trained_s/3600), synced: (.synced_at|todate), holder, paused}'
    aws s3 cp --only-show-errors "s3://$BUCKET/state/RUNTIME.json" - 2>/dev/null | jq '{runtime_h: (.total_s/3600), limit_h: (.limit_s/3600)}' || true
    for f in PROGRESS_MINIGIANT_P2_R10.md PROGRESS_MINIGIANT_P2_H2H.md; do
        aws s3 cp --only-show-errors "s3://$BUCKET/state/runs/$f" - | tail -2; done ;;
fetch)
    M=$(aws s3 cp --only-show-errors "s3://$BUCKET/state/MANIFEST.json" -)
    [ "$(echo "$M" | jq -r .paused)" = true ] || { echo "refusing: the cloud copy is not paused (aws_setup.sh pause first)"; exit 1; }
    REPO="$(cd "$HERE/../.." && pwd)"
    read -r -p "Overwrite this Mac's copy of the run (checkpoint, pool, watchdog state, progress files) with the cloud's? [yes/no] " a
    [ "$a" = yes ] || exit 1
    aws s3 sync "s3://$BUCKET/state/" "$REPO/" --exclude MANIFEST.json
    echo "fetched: episode $(echo "$M" | jq .episode); resume here with the RESUME note in runs/HOURLY_STATUS.md" ;;
*)
    sed -n 2,22p "$0"; exit 2 ;;
esac
