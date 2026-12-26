# Glossary

One line per project term, so agents and humans use the same words:

`- <term>: <meaning in this project>`

- official simulator: the AI Grand Prix simulator that qualification runs on; we do not have it in this repository
- stand-in: our own server that imitates the official simulator's UDP interface, with RotorPy physics behind it; it flies the check and, in real time, races
- dcl: package name for everything that speaks the official simulator's interface
- autopilot: any object with `step(Observation) -> Command`
- Observation: what the autopilot gets each step: IMU, optional attitude, optional camera frame, optional exact state
- Command: what the autopilot returns: thrust from 0 to 1 and three body rates in rad/s
- exact state: true position and velocity from our simulator, passed only by the RotorPy link in races; the stand-in uses it to draw and judge but never sends it
- NED: world axes north, east, down, in metres
- forward-right-down: body axes; positive pitch raises the nose, positive yaw turns right
- specific force: what an accelerometer measures, acceleration without gravity; level hover reads [0, 0, -9.81] in body axes
- link: the RotorPy wrapper that converts axes and thrust; nothing else touches RotorPy's axes
- nominal drone: the simulated drone with no randomisation
- hover thrust: the 0 to 1 thrust that holds the nominal drone level; 0.25 at thrust/weight 4
- gate pass: the drone's centre crosses the next gate's plane in the right direction with the whole sphere inside the opening
- gate hit: the drone's sphere touches the frame of any gate
- seed: the number that fixes a course and its mass, thrust and drag factors
- lost frame: a camera frame with a missing chunk, or skipped in frame_id after the first frame
- inner corners: the four corners of a gate's 1.5 m opening, named as seen from the camera
- scene: one generated image with its attitude and exact gate labels
- background style: a way of drawing a scene's background; test styles never appear in training
- detector: the network and decoding that turn one image into detections
- detection: four inner corners in pixels and a score from 0 to 1
- pose: a gate's centre relative to the drone in NED and its vision yaw
- vision yaw: the heading flown through a gate away from the camera; may be opposite to the course's gate yaw
- found gate: a gate matched to one detection by the evaluation rules in D34
- false gate: a detection that matches no gate, by the same rules
- vision pilot: the autopilot that flies on images, motion sensors and, if given, attitude only
- estimate: the vision pilot's own idea of its attitude, position, velocity and the gates, in a frame that starts at zero at the start
- sighting: one gate seen in one image, as an offset from the drone and a yaw
- partial gate: a gate with only 2 or 3 inner corners found
- known gate: a gate the estimate remembers
- scenery: the generated camera images of a race flown by vision
- flight controller: the board, or its program, that turns body rates and thrust into motor speeds: ArduPilot or Betaflight
- MSP: Betaflight's serial protocol for commands and readings
- lockstep: the flight controller's program and our physics wait for each other at every step
- cut: a test that stops all commands in flight
- exposure: how long the camera collects light for one image; turning during it blurs the image
- place: a 3D scan of a real place in which races are drawn, with its place file
- place file: the scale, ground and upward direction of a place, and where the scan comes from
- splat: one of the small coloured blobs a scan is made of
- free air: the parts of a place at least 1.2 m away from scanned things
- track: a fixed course copied from a real competition layout
- layout: the rough positions of a track's gates that the pilot knows before the start
- look: how gates and surroundings are drawn; `red` is like the competition's and has the track line
- track line: the blue band of the look `red`, from the start through the lower part of every gate opening
- interface race: a race in which the client flies the stand-in over UDP in real time
- skipped image: an image the stand-in never draws because 3 are still unfinished; not a lost frame
- late: how far the stand-in's physics falls behind real time; over 100 ms the race does not count
- racing line: a smooth, quick path through the next gates, planned by the pilot itself; not the blue track line
- leg: the part of the racing line from one gate to the next, a curve whose acceleration changes evenly
- wide course: a random course with 12 gates, legs of 6 to 30 m and sharper turns, flown without a layout
- far gate: in a flight without layout and line, a known gate never yet seen from within 15 m; its place moves 0.3 of the way to each sighting
- learned gates: the gates the pilot flew through in a first flight, saw from within 14 m and at least 12 times, in flown order; the layout of the second flight
