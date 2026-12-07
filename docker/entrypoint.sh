#!/bin/sh
# LogPulse container entrypoint.
#   serve (default)  analyse anything in $LOGPULSE_INPUT_DIR, then start the dashboard
#   analyze          analyse $LOGPULSE_INPUT_DIR and exit (headless)
#   rebuild          regenerate data/processed from data/raw (mount the LogHub files there)
#   test             run the pytest suite
#   anything else    run it as a command, e.g. `bash`
set -e
cd /app

analyze_inputs() {
    if [ -d "$LOGPULSE_INPUT_DIR" ] && [ -n "$(ls -A "$LOGPULSE_INPUT_DIR" 2>/dev/null)" ]; then
        # A host folder Docker created on the fly is owned by root; fall back rather than fail.
        mkdir -p "$LOGPULSE_OUTPUT_DIR" 2>/dev/null || true
        if [ ! -w "$LOGPULSE_OUTPUT_DIR" ]; then
            echo "[logpulse] $LOGPULSE_OUTPUT_DIR is not writable; writing results to /tmp/logpulse-output"
            LOGPULSE_OUTPUT_DIR=/tmp/logpulse-output
        fi
        echo "[logpulse] analysing files in $LOGPULSE_INPUT_DIR -> $LOGPULSE_OUTPUT_DIR"
        python scripts/run_pipeline.py --input "$LOGPULSE_INPUT_DIR" --output "$LOGPULSE_OUTPUT_DIR" || \
            echo "[logpulse] some input files failed; see messages above"
    else
        echo "[logpulse] no files in $LOGPULSE_INPUT_DIR; upload logs from the dashboard instead"
    fi
}

case "${1:-serve}" in
    serve)
        [ "${LOGPULSE_REBUILD:-0}" = "1" ] && python scripts/run_pipeline.py --rebuild
        analyze_inputs
        echo "[logpulse] dashboard on http://localhost:${STREAMLIT_SERVER_PORT:-8501}"
        exec streamlit run p5_ui/app.py
        ;;
    analyze)
        analyze_inputs
        ;;
    rebuild)
        exec python scripts/run_pipeline.py --rebuild
        ;;
    test)
        shift
        pip install --quiet --user -r requirements-dev.txt
        exec python -m pytest -q tests "$@"
        ;;
    *)
        exec "$@"
        ;;
esac
