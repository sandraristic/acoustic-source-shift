cd /home/claude/work2
python3 run2.py stack > run2_stack.log 2>&1
EP=8 python3 run3.py CNN ev5,s1to2,s2to1,block > run3_cnn.log 2>&1
