#!/bin/bash
# Runs ligtop with the "ligtop" conda environment (override with LIGTOP_ENV=/path/to/env).
ENV="${LIGTOP_ENV:-$(conda info --base 2>/dev/null)/envs/ligtop}"
if [ ! -x "$ENV/bin/python" ]; then
  echo "ligtop: conda env not found at $ENV. Create it with: conda env create -f environment.yml" >&2
  exit 1
fi
export PATH="$ENV/bin:$PATH"
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" exec "$ENV/bin/python" -m ligtop "$@"
