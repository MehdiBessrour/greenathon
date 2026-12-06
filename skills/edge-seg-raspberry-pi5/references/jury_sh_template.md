# jury.sh pattern (one-command official measurement)

Reference implementation: `/home/raki/Desktop/grenathon1.0/work/pi_a_copier/jury.sh`
(GitHub MehdiBessrour/greenathon `pi/jury.sh`), button variant `pi/jury_bouton.sh`.

Steps:
1. Read frozen runtime config (`pi_tuner_best.yaml`): model_dir, threads, NCNN flags, affinity (`taskset -c 1-3` if c123), OMP wait.
2. Checks: Chromium count, `vcgencmd get_throttled` (explain 0x80000), temperature, fan rpm.
3. Stop live demo (`pgrep -f "[l]ive/live_server.py"` -> kill -TERM).
4. Preflight: no other python bench/live/tuner; CPU busy < 15 % measured over 3 s from /proc/stat; wait until temp < 65 degC.
5. `bench_pi.py --n 300 --idle 20 --warmup 20 --fastmask 1 --config pi_tuner_best.yaml`.
6. Print table: model, size, input/threads, images, FPS (pts), p50, p95 (pts), network p50, net W (idle/bench), J/img, FPS/W,
   max temp, throttled seen, RAM; "Score embarqué x/10"; path of summary.json.
Wrapper on PC: `demarrer.sh --jury` (starts what is missing, runs jury_bouton.sh over SSH, prints table, demo resumes).
