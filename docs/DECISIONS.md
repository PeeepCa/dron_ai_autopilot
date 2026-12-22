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
- D28 (2026-12-22): torch and onnx are a separate extra `train`; the detector runs from an ONNX file through OpenCV | why: flying needs no new dependency, and tests run without torch | tasks: T16, T18, T20
- D29 (2026-12-22): the Observation contract stays as it is; the detector is not called by any autopilot in this batch. In the next batch the state estimator runs it once per new `frame_time`, outside the 60 Hz step | why: 15 ms here (perhaps more on the Jetson) does not fit safely in a 16.7 ms command period | tasks: T18
- D30 (2026-12-22): `locate` takes the attitude as an argument, and the caller must pass the attitude at the frame's time | why: Observation pairs the newest attitude with an older frame; at 3 rad/s, 33 ms is almost 6 degrees; our scenes and video have no such delay | tasks: T19, T23
- D31 (2026-12-22): corners are named top-left, top-right, bottom-right, bottom-left of the upright gate as seen from the camera, and vision yaw is the heading flown through the gate away from the camera | why: front and back look the same, so an image cannot give the course's direction; the estimator must settle that | tasks: T17, T18, T19
- D32 (2026-12-22): the detector covers roll within 0.6 rad; near and beyond 45 degrees it is neither trained nor tested | why: the names of a square's corners become ambiguous there, and our controller limits tilt to 35 degrees; turning the image upright by the known roll is the next step if faster flight needs it | tasks: T17
- D33 (2026-12-22): pose fits only centre and yaw of an upright gate, from two starting yaws (not from OpenCV's IPPE, which fails on exactly head-on views) | why: the attitude is known, so two fewer unknowns settle the mirror ambiguity and reduce yaw error; assumes gates stand upright | tasks: T19
- D34 (2026-12-22): assumption: evaluation rules. One detection per gate and one gate per detection; found means a mean corner error below the larger of 5 px and 15% of the gate's size in the image (square root of the opening's area). Corner error counts all found gates of at least 12 px; found share, distance and yaw count gates 3 to 10 m away with four visible corners. False means unmatched and not centred on a gate that is partly visible, partly hidden or under 12 px; at most one detection is excused per such gate; a second detection of one gate and a misplaced one on a fully visible gate are false | why: the spec does not define these, and yaw of far gates cannot be measured from a few pixels | tasks: T21
- D35 (2026-12-22): gates with fewer than four found corners are dropped | why: simplest rule; the cost is no detection in the last metres before a gate, which the state estimator must bridge | tasks: T18
- D36 (2026-12-22): overlapping gates are separated by each corner's predicted centre and size, and hidden corners are not trained as visible | why: on a straight course the next gate is seen through the opening of the nearer one | tasks: T17, T18
- D37 (2026-12-22): training length is set in minutes and scenes are made during training | why: endless fresh images without a stored data set; the cost is that a run cannot be repeated exactly, so the committed file and its record are the reference | tasks: T20, T22
- D38 (2026-12-22): tuning uses test seeds from 100000, the accepted figures use seeds from 0 | why: choosing models on the acceptance images would make their figures too good | tasks: T21, T22
- D39 (2026-12-22): assumption: gates are drawn as flat frames without their 0.26 m depth, all in the same camera model | why: the same as camera.draw and the trial; seen from the side, a real gate's depth hides part of the opening, so real images may do worse | tasks: T17
- D40 (2026-12-22): assumption: on JetPack 7.2 the PyPI torch 2.16.0 for Python 3.12 runs on the Jetson GPU, replacing D15 | why: this version is reported to run there in another project; not yet run in this one | tasks: T16, T22, T24
- D41 (2026-12-22): the zero-thrust test will compare against expected air drag, not zero | why: 0.46 of the 0.5 limit is real drag, so the old limit left almost no margin | tasks: T15
- D42 (2026-12-22): real images from the TII racing dataset (github.com/tii-racing/drone-racing-dataset, CC BY 4.0) are added to training, asked for by Josef | why: the trial detector, trained only on generated images, found 0 of 148 real gates; this dataset labels the four inner corners, and its opening is 1.52 m against our 1.5 m. Only the autonomous flights (5 GB) are used | tasks: T25, T22, T24
- D43 (2026-12-22): results on real images are reported but have no limit in this batch | why: all flights are in one hall with one gate design, so a good figure there does not prove other gates or halls; the labels do not mark hidden corners | tasks: T25, T22
