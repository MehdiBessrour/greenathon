# Live demo + Live Monitor + jury view (single inference)

Files: `pi_a_copier/live/{live_server.py,index.html,simulation.html,simulation.js,scene.js,vendor/three-r160.min.js}`.
- `/metrics.json` (mode direct|simulation), `/frame.jpg`, `/summary.json`, `/api/start|stop|model`,
  `/simulation.json?v=2&after=id` (claims Pi only from visible up-to-date tabs, 4 s lease), `/api/sim_release[?claim=1]`
  (sendBeacon on hide/close; claim blocks sim 15 s), `/api/jury` (setsid jury_bouton.sh), `/jury_result.json`
  (summary + latency/sensor series -> same tiles/charts), `/trajectory.json`, `/panorama.jpg`.
- Drone trajectory from video: `scripts/24_sim_trajectory.py` -> cv2.phaseCorrelate between consecutive frames (Hanning
  window, 320x320), cumulative x/y, speed at 2 cm/px, panorama mosaic as static 3D ground; cached JSON; playback synced to
  video time (frame index = elapsed * fps).
- Index page: banner + "Reprendre ici" when simulation holds the Pi; jury results fill the SAME tiles; auto back after 60 s.
- Don't auto-open the Live Monitor from launch scripts (a background tab used to hold the Pi).
