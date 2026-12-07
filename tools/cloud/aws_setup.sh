#!/bin/bash
# On the Mac: the AWS side of the cloud run. Needs the AWS CLI v2, signed in.
#
#   aws_setup.sh init                      FREE: bucket, alert topic (+ your email, typed, never stored),
#                                          IAM role, security group (no inbound), launch template,
#                                          Auto Scaling group at 0, heartbeat alarm, budget alerts
#   aws_setup.sh upload                    the paused run to S3 (pack_state.sh; storage: cents)
#   aws_setup.sh bench --i-accept-costs    COSTS MONEY: one spot c8g.16xlarge for the 1-hour benchmark;
#                                          it terminates itself when done (hard stop at 2.5 h)
#   aws_setup.sh train --i-accept-costs    COSTS MONEY: the group to 1; training runs until `pause`
#   aws_setup.sh pause                     clean pause on the instance, then the group to 0
#   aws_setup.sh status                    instance, last sync, newest benchmark rows (from S3)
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
ASG="$NAME-asg"; LT="$NAME-lt"; ROLE="$NAME-role"; SGN="$NAME-sg"; ALARM="$NAME-heartbeat"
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
EOT
apt-get update -q && apt-get install -yq unzip curl jq
curl -sSL https://awscli.amazonaws.com/awscli-exe-linux-aarch64.zip -o /tmp/awscli.zip && unzip -q /tmp/awscli.zip -d /tmp && /tmp/aws/install
mkdir -p /opt/clash && /usr/local/bin/aws s3 sync s3://$BUCKET/cloud /opt/clash --region $REGION && chmod +x /opt/clash/*.sh
/opt/clash/bootstrap.sh $1
EOF
}

case "$cmd" in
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
    if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
        aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
            '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
        aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
        aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
        aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
    fi
    aws iam put-role-policy --role-name "$ROLE" --policy-name "$NAME-access" --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
 {\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\"],\"Resource\":\"arn:aws:s3:::$BUCKET\"},
 {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\"],\"Resource\":\"arn:aws:s3:::$BUCKET/*\"},
 {\"Effect\":\"Allow\",\"Action\":\"sns:Publish\",\"Resource\":\"$TOPIC_ARN\"},
 {\"Effect\":\"Allow\",\"Action\":[\"cloudwatch:PutMetricData\",\"ec2:DescribeInstances\",\"ec2:DescribeSpotPriceHistory\"],\"Resource\":\"*\"},
 {\"Effect\":\"Allow\",\"Action\":\"autoscaling:SetDesiredCapacity\",\"Resource\":\"arn:aws:autoscaling:$REGION:$ACCOUNT:autoScalingGroup:*:autoScalingGroupName/$ASG\"}]}"
    VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text | tr '\t' ',')
    SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SGN" Name=vpc-id,Values="$VPC" --query 'SecurityGroups[0].GroupId' --output text)
    [ "$SG" != None ] || SG=$(aws ec2 create-security-group --group-name "$SGN" --description "clash training: no inbound" --vpc-id "$VPC" --query GroupId --output text)
    # Canonical's newest Ubuntu 24.04 arm64 image, by an EC2 call (the IAM user needs no SSM read for it).
    AMI=$(aws ec2 describe-images --owners 099720109477 --filters "Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-arm64-server-*" \
          "Name=state,Values=available" --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
    cat > "$CFG" <<EOF
BUCKET=$BUCKET
REGION=$REGION
TOPIC_ARN=$TOPIC_ARN
EOF
    sleep 10   # IAM is eventually consistent
    LTDATA="{\"ImageId\":\"$AMI\",\"IamInstanceProfile\":{\"Name\":\"$ROLE\"},\"SecurityGroupIds\":[\"$SG\"],
 \"MetadataOptions\":{\"HttpTokens\":\"required\"},\"UserData\":\"$(userdata train | base64 | tr -d '\n')\",
 \"BlockDeviceMappings\":[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}],
 \"TagSpecifications\":[{\"ResourceType\":\"instance\",\"Tags\":[{\"Key\":\"Name\",\"Value\":\"$NAME\"}]}]}"
    if aws ec2 describe-launch-templates --launch-template-names "$LT" >/dev/null 2>&1; then
        aws ec2 create-launch-template-version --launch-template-name "$LT" --launch-template-data "$LTDATA" >/dev/null
        aws ec2 modify-launch-template --launch-template-name "$LT" --default-version '$Latest' >/dev/null
    else
        aws ec2 create-launch-template --launch-template-name "$LT" --launch-template-data "$LTDATA" >/dev/null
    fi
    OVR=$(for t in $TRAIN_INSTANCE_TYPES; do printf '{"InstanceType":"%s"},' "$t"; done | sed 's/,$//')
    MIP="{\"LaunchTemplate\":{\"LaunchTemplateSpecification\":{\"LaunchTemplateName\":\"$LT\",\"Version\":\"\$Latest\"},\"Overrides\":[$OVR]},
 \"InstancesDistribution\":{\"OnDemandBaseCapacity\":0,\"OnDemandPercentageAboveBaseCapacity\":0,\"SpotAllocationStrategy\":\"price-capacity-optimized\"}}"
    if [ "$(aws autoscaling describe-auto-scaling-groups --auto-scaling-group-names "$ASG" --query 'length(AutoScalingGroups)')" = 0 ]; then
        aws autoscaling create-auto-scaling-group --auto-scaling-group-name "$ASG" --min-size 0 --max-size 1 \
            --desired-capacity 0 --vpc-zone-identifier "$SUBNETS" --mixed-instances-policy "$MIP"
    fi
    aws cloudwatch put-metric-alarm --alarm-name "$ALARM" --namespace Clash --metric-name Heartbeat \
        --statistic SampleCount --period 600 --evaluation-periods 3 --threshold 1 --comparison-operator LessThanThreshold \
        --treat-missing-data breaching --alarm-actions "$TOPIC_ARN" --alarm-description "No sync from the training instance for 30 min"
    aws cloudwatch disable-alarm-actions --alarm-names "$ALARM"
    aws budgets create-budget --account-id "$ACCOUNT" --budget "{\"BudgetName\":\"$NAME\",\"BudgetLimit\":{\"Amount\":\"$CREDITS_USD\",\"Unit\":\"USD\"},
 \"TimeUnit\":\"ANNUALLY\",\"BudgetType\":\"COST\",\"CostTypes\":{\"IncludeCredit\":false,\"IncludeRefund\":false}}" \
        --notifications-with-subscribers "$(for p in 20 50 80; do printf '{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":%s,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"%s"}]},' $p "$EMAIL"; done | sed 's/,$//; s/^/[/; s/$/]/')" \
        2>/dev/null || echo "(budget alerts: already there, or add them in Billing > Budgets)"
    echo "init done: bucket $BUCKET, group $ASG at 0 instances. Nothing is running and nothing is billed per hour."
    ;;
upload)
    "$HERE/pack_state.sh" "$@" ;;
bench)
    need_ok "${1:-}"
    IID=$(aws ec2 run-instances --launch-template LaunchTemplateName="$LT" --instance-type "$BENCH_INSTANCE_TYPE" \
        --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
        --instance-initiated-shutdown-behavior terminate --user-data "$(userdata bench)" \
        --query 'Instances[0].InstanceId' --output text)
    echo "benchmark instance $IID: setup about 30 min, then 1 h; results by email and in s3://$BUCKET/results/" ;;
train)
    need_ok "${1:-}"
    aws autoscaling set-desired-capacity --auto-scaling-group-name "$ASG" --desired-capacity 1
    aws cloudwatch enable-alarm-actions --alarm-names "$ALARM"
    echo "training instance requested; an email arrives when it has resumed (about 30 min)" ;;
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
        --query 'AutoScalingGroups[0].{desired:DesiredCapacity,instances:Instances[].[InstanceId,InstanceType,LifecycleState]}' --output json
    aws s3 cp --only-show-errors "s3://$BUCKET/state/MANIFEST.json" - | jq '{episode, trained_h: (.trained_s/3600), synced: (.synced_at|todate), holder, paused}'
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
    sed -n 2,16p "$0"; exit 2 ;;
esac
