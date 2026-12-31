python3 run3.py MelRF uuid,ev5,dev_purged,block,s1to2,s2to1 > run3_melrf.log 2>&1
python3 run3.py MelSVM uuid,ev5,dev_purged,block,s1to2,s2to1 > run3_melsvm.log 2>&1
python3 run2.py stack > run2_stack.log 2>&1
EP=8 python3 run3.py CNN ev5,block > run3_cnn.log 2>&1
