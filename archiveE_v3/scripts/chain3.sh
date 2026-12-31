cd /home/claude/work2
while pgrep -f chain2.sh >/dev/null; do sleep 20; done
EP=8 python3 run3.py CNN mic_purged > run3_cnn2.log 2>&1
