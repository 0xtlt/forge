#!/bin/sh
# `c++` of the Linux container (see cc.sh).
exec "$(dirname "$0")/exec.sh" c++ "$@"
