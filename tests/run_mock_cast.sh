#!/bin/bash
# The single-precision cast contractors against the plain ones, on mock data.
#
#     run_mock_cast.sh <utilities build dir> <run dir>
#
# e.g. Hadrons/build_cpu/utilities and a scratch directory. Build first with
#
#     make A2AMesonFieldProductJH A2AMesonFieldCast FlexibleContractorDense K2pipiContractorDense \
#          FlexibleContractorDenseCast K2pipiContractorDenseCast
#
# K2pipiContractorDenseCast and FlexibleContractorDenseCast round every input
# to single precision on read and contract in double. Using the mock suite's
# fields and Dense par files (gen_mock_dense_suite.py), with A2AMesonFieldCast
# making single-precision copies of the field and product trees (<dir>_f;
# files already in single precision are copied as they are):
#
#   dense_d   plain contractor, double inputs (the suite's own par files)
#   dense_f   plain contractor, single inputs
#   cast_f    cast contractor, single inputs
#   cast_d    cast contractor, double inputs
#
# check_mock_cast.py then requires cast_f == dense_f bit for bit (rounding
# single-precision data changes nothing), cast_d == dense_f bit for bit
# (rounding on read is storing in single precision), and dense_d != dense_f
# (the cast did happen), printing the largest relative difference of the last.
set -e

bin=$(realpath "$1")
run=$(realpath -m "$2")
here=$(dirname "$(realpath "$0")")

python3 "$here/gen_mock_dense_suite.py" "$run" > /dev/null
cd "$run"
"$bin/A2AMesonFieldProductJH" par.product.test.xml > log.A2AMesonFieldProductJH 2>&1

for d in in_single in_ts test; do
    "$bin/A2AMesonFieldCast" --src "$d" --dst "${d}_f" > "log.cast.$d" 2>&1 || true
    for f in "$d"/*.h5; do
        [ -e "${d}_f/$(basename "$f")" ] || cp "$f" "${d}_f/"
    done
done

for p in flexible k2pipi; do
    sed -e "s#/in_single/#/in_single_f/#g" -e "s#/in_ts/#/in_ts_f/#g" \
        -e "s#/test/#/test_f/#g" par.$p.test.xml > par.$p.f.xml
    for v in dense_d dense_f cast_f cast_d; do
        src=par.$p.test.xml
        [ "${v#*_}" = f ] && src=par.$p.f.xml
        sed -e "s#<output>\(.*\)</output>#<output>\1_$v</output>#" "$src" > par.$p.$v.xml
    done
done

for v in dense_d dense_f cast_f cast_d; do
    suffix=""
    [ "${v%_*}" = cast ] && suffix=Cast
    "$bin/FlexibleContractorDense$suffix" par.flexible.$v.xml > log.flexible.$v 2>&1
    "$bin/K2pipiContractorDense$suffix"   par.k2pipi.$v.xml   > log.k2pipi.$v 2>&1
done

python3 "$here/check_mock_cast.py" "$run"
