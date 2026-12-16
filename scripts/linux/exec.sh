#!/bin/sh
# Runs a command in the Linux container, in the current directory when it
# is mounted there. Used as cargo's target runner and by cc.sh / c++.sh.
#
# Files the host has just written can show up in the container with a stale
# size for a moment (an empty object file is silently skipped by GNU ld,
# which then reports undefined symbols). So the size of every argument that
# is a file is passed along, and the command only starts once the container
# sees the same sizes.
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=$("$HERE/container.sh" name)
sizes=
for a in "$@"; do
    if [ -f "$a" ]; then
        sizes="$sizes$(wc -c <"$a" | tr -d ' ') $a
"
    fi
done
exec docker exec -i "$NAME" sh -c '
cd "$1" 2>/dev/null
sizes=$2
shift 2
fresh() {
    printf "%s\n" "$sizes" | while read -r size path; do
        [ -z "$path" ] && continue
        [ "$(stat -c %s "$path" 2>/dev/null)" = "$size" ] || exit 1
    done
}
n=0
until fresh || [ $n -ge 100 ]; do
    n=$((n + 1))
    sleep 0.05
done
exec "$@"' sh "$PWD" "$sizes" "$@"
