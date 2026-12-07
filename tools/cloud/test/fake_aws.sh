#!/bin/bash
# The AWS CLI's stand-in for the container test. `s3 cp` and `s3 sync` work on /fake_s3 (a folder
# laid out like the bucket: pack_state.sh --to-dir); sns publishes are kept in /fake_s3/sns.log;
# every call is logged to /fake_s3/aws_calls.log; the rest answers like a quiet account.
echo "$(date '+%F %T') aws $*" >> /fake_s3/aws_calls.log
map() { case "$1" in s3://*/*) echo "/fake_s3/${1#s3://*/}";; s3://*) echo /fake_s3;; *) echo "$1";; esac; }
svc="${1:-}"; sub="${2:-}"; shift 2 2>/dev/null
case "$svc $sub" in
"s3 cp"|"s3 sync")
    pos=(); opts=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --exclude) opts+=(--exclude "$2"); shift 2;;
            --delete) opts+=(--delete); shift;;
            --region) shift 2;;
            --*) shift;;
            *) pos+=("$1"); shift;;
        esac
    done
    src=$(map "${pos[0]}"); dst=$(map "${pos[1]}")
    if [ "$sub" = cp ]; then
        [ -f "$src" ] || { echo "fake s3: no such object ${pos[0]}" >&2; exit 1; }
        if [ "$dst" = - ]; then cat "$src"; exit 0; fi
        mkdir -p "$(dirname "$dst")" && cp "$src" "$dst"
    else
        [ -d "$src" ] || { echo "fake s3: no such prefix ${pos[0]}" >&2; exit 1; }
        mkdir -p "$dst" && rsync -a "${opts[@]}" "${src%/}/" "${dst%/}/"
    fi ;;
"sns publish")
    { echo "---- $(date '+%F %T')"; printf '%s\n' "$@"; } >> /fake_s3/sns.log ;;
"ec2 describe-instances") echo terminated ;;
"ec2 describe-spot-price-history") echo 0.77 ;;
*) : ;;
esac
