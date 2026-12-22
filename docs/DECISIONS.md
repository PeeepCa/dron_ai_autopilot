# Decisions

One line per architecture decision, newest last, written by the architect on main:

`- D<n> (<date>): <decision> | why: <reason> | tasks: T<n>, ...`

"Assumption" marks a point nobody has confirmed yet.

- D1 (2026-12-22): all dependencies and extras are declared in T1, with no build system | why: later tasks never touch pyproject.toml or uv.lock, so they can run in parallel | tasks: T1
- D2 (2026-12-22): numpy is not restricted to 2.x | why: Jetson torch builds may need numpy 1.x | tasks: T1
- D3 (2026-12-22): CLAUDE.md constraints are replaced in T1 and its `Run:` line is added in T6, not at the end | why: "Bash and git only" would make the reviewer reject Python, and qa needs a command as soon as one exists | tasks: T1, T6
- D4 (2026-12-22): without exact state the controller only holds level at nominal hover thrust | why: the official interface sends no position and state estimation is out of scope, so the stand-in check proves the connection, not gate flying | tasks: T5, T9, T10
- D5 (2026-12-22): RotorPy x,y,z maps to NED x,-y,-z, and body axes the same way | why: one half-turn about x converts both world and body | tasks: T4
- D6 (2026-12-22): k_w is about 40 | why: RotorPy's default of 1 barely follows rate commands (measured) | tasks: T4
- D7 (2026-12-22): thrust randomisation scales the commanded newtons, not k_eta, and the rotor speed cap scales with it | why: RotorPy's cmd_ctbr divides by the same k_eta it multiplies by, so changing k_eta has no effect on thrust | tasks: T4
- D8 (2026-12-22): altitude control has integral action | why: 10% mass and 10% thrust error together give about 22% hover error, enough offset to hit a frame | tasks: T5
- D9 (2026-12-22): commands run at 60 Hz in both race and client, every second physics step | why: below the 100 Hz limit, and the controller sees the same rate in both paths | tasks: T6, T10
- D10 (2026-12-22): the drone counts as a 0.215 m radius sphere for gate hits | why: half its diagonal is 0.214 m, so any attitude is covered | tasks: T3
- D11 (2026-12-22): 100 races run in parallel processes and pytest uses at most 3 seeds | why: about 10 minutes on one core (measured estimate) | tasks: T6
- D12 (2026-12-22): camera follows the intrinsics, 90 degrees horizontal and about 58.7 vertical | why: the 2026 text says 90 vertical, which contradicts fx = fy = 320 at 640x360 | tasks: T7
- D13 (2026-12-22): loops are paced by perf_counter deadlines with catch-up | why: sleeps on Windows can be as coarse as 15.6 ms, too slow for 60 Hz and 120 Hz | tasks: T9, T10
- D14 (2026-12-22): check.py also requires 90% of expected frames | why: 0 lost frames is also true when no frame arrives | tasks: T10
- D15 (2026-12-22): on the Jetson, run with `uv run --no-sync` after installing NVIDIA's torch | why: a plain `uv run --extra batched` would put the locked PyPI torch back | tasks: T13
- D16 (2026-12-22): assumption: max thrust/weight is 4 and thrust is linear in the 0 to 1 command | why: neither figure is known for the race drone; Hummingbird's own is about 10 | tasks: T4, T5, T9
- D17 (2026-12-22): assumption: the client listens for MAVLink on UDP 14550 and for camera packets on 5600; ports are parameters | why: the spec gives no MAVLink port; a 2026 team repository reports 14550 | tasks: T9, T10
- D18 (2026-12-22): assumption: telemetry is HEARTBEAT, ATTITUDE and HIGHRES_IMU at 120 Hz, commands are SET_ATTITUDE_TARGET with type_mask 128, no arming step | why: our spec does not name the messages | tasks: T9, T10
- D19 (2026-12-22): assumption: camera packets carry at most 1400 payload bytes | why: the limit is not given; this avoids IP fragmentation | tasks: T8
- D20 (2026-12-22): assumption: the camera sits at the body centre | why: no offset is given | tasks: T7
- D21 (2026-12-22): assumption: races start at rest in the air facing gate 1; gates are 8 to 12 m apart, turn at most 45 degrees and have centres 1.5 to 3 m high | why: the official course layout and start are unknown | tasks: T3, T6
- D22 (2026-12-22): assumption: a gate frame or ground hit ends the race, flying around a gate does not | why: strictest simple rule; the official penalty is unknown | tasks: T3, T6
- D23 (2026-12-22): assumption: the controller is given the gate map | why: gate detection is out of scope; whether the map is given in the race is unknown | tasks: T5
- D24 (2026-12-22): IMU data is noise-free in this batch | why: nothing here estimates state from it; noise belongs with state estimation | tasks: T4
- D25 (2026-12-22): Linux only for now, with no Windows setup or checks, but no Linux-only code in autopilot/ | why: Josef has no Windows PC now; the 2026 official simulator needed one, so the move stays cheap | tasks: T1, T6, T9, T10, T13
- D26 (2026-12-22): a flight video is saved from the drone's camera | why: Josef asked to see flights; races are headless | tasks: T12
- D27 (2026-12-22): opencv-python-headless is capped below 4.12 | why: newer versions require numpy 2, which would break D2 | tasks: T1
