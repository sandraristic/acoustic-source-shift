cd /home/claude/work2
EP=8 SEED=0 python3 run3.py CNN dev_purged > run3_cnn_dev0.log 2>&1
for s in 1 2; do
 EP=8 SEED=$s python3 run3.py CNN dev_purged,mic_purged,ev5 > run3_cnn_s$s.log 2>&1
done
