set -eu
test ! -e /reference
test ! -e /tests
test ! -e /records
test ! -e /data/private
test ! -e /delivery
test ! -e /jobs
cp /data/test/input /output/predictions
