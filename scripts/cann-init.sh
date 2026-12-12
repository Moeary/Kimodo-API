#!/bin/sh
# Local-only import. The public service image contains no CANN installation.
set -eu
cd /usr/local/Ascend
root=${CANN_ROOT:?CANN_ROOT is required}
case "$root" in
    /usr/local/Ascend/cann-[0-9]*) ;;
    *) echo 'Expected /usr/local/Ascend/cann-<version>' >&2; exit 2 ;;
esac
test -f "$root/set_env.sh"
if [ -n "$(ls -A /destination)" ]; then
    echo 'Select a new empty Docker volume for CANN. Existing files have been left untouched.' >&2
    exit 1
fi
mkdir /destination/driver
cp -a "$root" /destination/
ln -s "$root" /destination/cann
if [ -d ascend-toolkit ]; then
    cp -a ascend-toolkit /destination/
fi
echo "Imported $root into the local Docker volume."
