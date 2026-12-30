#!/bin/bash
# The main process of a part C pod on the plain CUDA base image. launch_runpod.py
# sends this file as the pod's command (entrypoint /bin/bash -c).
#
# 1. SSH. With startSsh, RunPod puts the account's public keys in PUBLIC_KEY. The base
#    image has no sshd, so this installs one, as RunPod's minimal pod image does.
# 2. Guard. The pod is created with restarts NEVER and terminateOnExit, so RunPod
#    terminates the pod when this script exits. It exits at MLSYSIM_C_END_EPOCH (the
#    pod's creation plus its time limit), NO_RUN minutes after it started if no run
#    has started (the launcher died first), or IDLE minutes after the run ended
#    unfetched. A run has ended when it wrote its exit code or its process is gone.
# MLSYSIM_C_WORK, MLSYSIM_C_GUARD_POLL_S and MLSYSIM_C_GUARD_ONLY=1 (no SSH step) are
# for the tests, which run the guard on a laptop with short limits.
set -u
IDLE_S=${MLSYSIM_C_IDLE_S:-$(( ${MLSYSIM_C_IDLE_MINUTES:-20} * 60 ))}
NO_RUN_S=${MLSYSIM_C_NO_RUN_S:-$(( ${MLSYSIM_C_NO_RUN_MINUTES:-30} * 60 ))}
POLL_S=${MLSYSIM_C_GUARD_POLL_S:-15}
START=$(date +%s)
END=${MLSYSIM_C_END_EPOCH:-$(( START + 120 * 60 ))}
WORK=${MLSYSIM_C_WORK:-/root/mlsysim-c-work}
mkdir -p "$WORK"
log() { echo "$(date -u +%FT%TZ) $*" >> "$WORK/guard.log"; }
log "guard started: ends at epoch $END, no run ${NO_RUN_S}s, idle ${IDLE_S}s"
if [ "${MLSYSIM_C_GUARD_ONLY:-0}" != 1 ]; then
    export DEBIAN_FRONTEND=noninteractive
    if ! command -v sshd >/dev/null 2>&1 && ! test -x /usr/sbin/sshd; then
        apt-get update -qq && apt-get install -y -qq --no-install-recommends openssh-server >/dev/null \
            || log "openssh-server was not installed"
    fi
    mkdir -p /root/.ssh /run/sshd
    chmod 700 /root/.ssh
    if [ -n "${PUBLIC_KEY:-}" ]; then
        printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
        chmod 600 /root/.ssh/authorized_keys
    else
        log "PUBLIC_KEY is empty, so no key can log in"
    fi
    ssh-keygen -A >/dev/null 2>&1
    /usr/sbin/sshd || log "sshd did not start"
    log "sshd started"
fi
alive() {  # kill -0 alone also passes for a zombie
    p="$(cat "$WORK/run.pid" 2>/dev/null)"
    kill -0 "$p" 2>/dev/null && ! grep -qs '^State:[[:space:]]*Z' "/proc/$p/status"
}
DONE_AT=""
while :; do
    NOW=$(date +%s)
    if [ "$NOW" -ge "$END" ]; then
        log "time limit reached, ending the pod"
        exit 0
    fi
    if [ ! -e "$WORK/run.pid" ]; then
        if [ $((NOW - START)) -ge "$NO_RUN_S" ]; then
            log "no run started within ${NO_RUN_S}s, ending the pod"
            exit 0
        fi
    elif [ -z "$DONE_AT" ]; then
        if [ -s "$WORK/exit_code" ]; then
            DONE_AT=$NOW
        elif ! alive; then
            log "the run's process is gone without an exit code"
            DONE_AT=$NOW
        fi
    fi
    if [ -n "$DONE_AT" ] && [ $((NOW - DONE_AT)) -ge "$IDLE_S" ]; then
        log "the run ended ${IDLE_S}s ago and was not fetched, ending the pod"
        exit 0
    fi
    sleep "$POLL_S"
done
