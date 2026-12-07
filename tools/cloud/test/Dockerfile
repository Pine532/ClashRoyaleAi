# The container test's stand-in for an EC2 Ubuntu 24.04 arm64 instance: systemd as PID 1
# (the scripts install units), the `ubuntu` user (uid 1000, already in the image, as on EC2),
# and fake_aws.sh as the AWS CLI. Nothing else is preinstalled: bootstrap.sh installs the rest.
ARG TARGETPLATFORM
FROM ubuntu:24.04
RUN apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -yq systemd systemd-sysv dbus sudo curl \
    ca-certificates rsync && apt-get clean && rm -rf /var/lib/apt/lists/*
COPY fake_aws.sh /usr/local/bin/aws
RUN chmod +x /usr/local/bin/aws
STOPSIGNAL SIGRTMIN+3
CMD ["/sbin/init"]
