#!/bin/bash
# simrun.sh <artifact dir> <name> <-D flags...> : build the harness against the artifact's generated_kernels.cpp
# (no FastRPC entry) and run it under hexagon-sim (QuRT via runelf + run_main_on_hexagon_sim).
set -e
source ~/qb/env.sh
A=$(readlink -f $1); NAME=$2; shift 2
W=/home/kevin/megakernel/fm-oplib/spike/sim/$NAME; mkdir -p $W
S=$HEXAGON_SDK_ROOT; T=$HEXAGON_TOOLS_ROOT
FTT=/home/kevin/megakernel/fm-oplib/src/flagmega/codegen/cpp/ftt/include
$T/bin/hexagon-clang++ -mv73 -mhvx -mhvx-length=128B -mhvx-ieee-fp -G0 -fPIC -shared -O2 -std=c++20 \
  -fno-exceptions -fno-rtti -DFTT_ARCH_HEXAGON -I$FTT -I$S/incs -I$S/incs/stddef -I$S/rtos/qurt/computev73/include/qurt -I$S/rtos/qurt/computev73/include/posix \
  -DGEN="\"$A/generated_kernels.cpp\"" -DOPNAME="\"$NAME\"" "$@" \
  /home/kevin/megakernel/fm-oplib/scripts/hexagon_provider/oplib_spike/harness.cpp -o $W/test.so 2> $W/build.log || { tail -20 $W/build.log; exit 1; }
echo "$S/rtos/qurt/computev73/debugger/lnx64/qurt_model.so" > $W/osm.cfg
echo "$T/lib/iss/qtimer.so --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" > $W/q6ss.cfg
echo "$T/lib/iss/l2vic.so 32 0xFC910000" >> $W/q6ss.cfg
cd $W
timeout 1200 $T/bin/hexagon-sim -mv73 --usefs=$T/target/hexagon/lib/v73/G0/pic --simulated_returnval \
  --cosim_file q6ss.cfg --l2tcm_base 0xd800 --rtos osm.cfg $S/rtos/qurt/computev73/sdksim_bin/runelf.pbn -- \
  $S/libs/run_main_on_hexagon/ship/hexagon_toolv19_v73/run_main_on_hexagon_sim stack_size=0x4000000 -- test.so > out.txt 2>&1; grep -h "nmse\|returned" out.txt
echo "sim exit ${PIPESTATUS[0]}"
