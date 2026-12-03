#!/bin/sh
# FarmPulse container entrypoint.
#   demo      (default) evaluate the saved agents on the held-out farm, then serve the web app
#   evaluate  only print the evaluation (add --quick for 3 seeds x 100 cases)
#   serve     only serve the cow simulator on port 8000
#   test      run the test suite
#   train     retrain the agents (not needed: the weights ship in the image)
set -e
serve() {
  echo
  echo "Cow simulator: http://localhost:8000  (start the container with -p 8000:8000 to open it; Ctrl+C to stop)"
  exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --log-level warning
}
cmd="${1:-demo}"
[ $# -gt 0 ] && shift
case "$cmd" in
  demo)     python -m farmpulse.evaluate "$@"
            if [ "${FARMPULSE_SERVE:-1}" = "1" ]; then serve; fi ;;
  evaluate) exec python -m farmpulse.evaluate "$@" ;;
  serve)    serve ;;
  test)     exec python -m pytest -q -p no:cacheprovider "$@" ;;
  train)    exec python -m farmpulse.train "$@" ;;
  *)        exec "$cmd" "$@" ;;
esac
