#!/bin/sh
# Run from the service root with its test venv active. No host session sockets.
set -eu
[ "${TEST_ISOLATION:-}" = 1 ] && [ -n "${VIRTUAL_ENV:-}" ] || exit 2
ui=$(realpath "${1:?pass the directory with dist and src-tauri}")
runtime=/run/user/$(id -u)
exec bwrap --die-with-parent --unshare-all --new-session --clearenv \
    --ro-bind /usr /usr --ro-bind /etc /etc --symlink usr/bin /bin \
    --symlink usr/lib /lib --symlink usr/lib /lib64 --dev /dev --proc /proc \
    --tmpfs /tmp --tmpfs /run --dir /home/test \
    --ro-bind "$VIRTUAL_ENV" /venv --ro-bind worker /service/worker --ro-bind skills/kimi /service/skills/kimi \
    --ro-bind tests /service/tests --ro-bind config.example.toml /service/config.example.toml \
    --ro-bind "$ui/dist" /dist \
    --ro-bind "$ui/src-tauri/target/release/panopticat-desktop" /client \
    --setenv PATH /usr/bin:/bin --setenv LANG C.UTF-8 --setenv HOME /home/test \
    --setenv XDG_RUNTIME_DIR "$runtime" --setenv DBUS_SESSION_BUS_ADDRESS "unix:path=$runtime/bus" \
    --setenv GDK_BACKEND x11 --setenv WEBKIT_DISABLE_DMABUF_RENDERER 1 \
    --setenv PANOPTICAT_DESKTOP_ONLY 1 --setenv TEST_ISOLATION 1 \
    --chdir /service /bin/sh -ec '
        umask 077
        mkdir -p "$XDG_RUNTIME_DIR"
        dbus-daemon --session --address="$DBUS_SESSION_BUS_ADDRESS" --fork
        exec xvfb-run -a -s "-screen 0 1440x960x24" /venv/bin/python -Bu -m tests.native_restart "$@"
    ' test "${2:-60}" "${3:-30}"
