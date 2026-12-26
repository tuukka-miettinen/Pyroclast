#!/bin/sh
# Start or stop the Pyroclast server on Linux, and open its page in the browser: ./pyroclast.sh start|stop|status|restart [MODEL]. See tools/start.py.
exec python3 "$(dirname "$0")/tools/start.py" "$@"
