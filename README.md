# Experiments-philip


ants.html:  Ants are particles interacting with a lattice of values (pheremones), trying to move a T-shaped object through two barriers with openings, as demonstrated by real ants at https://www.youtube.com/watch?v=j9xnhmFA7Ao  The goal here is to try and find the simplest rules for the ants that allows them to solve this problem.

neural-ants/public/index.html:  Compiled 3-layer Neural Cellular Automaton solving double-barrier collective ant transport across 8/8 orientations. Scouting ants lay obstacle-aware pheromones through both 55 px slits while carrier ants run a 3x3 local ReLU network (262 float32 weights, 12 channels, zero clock, zero training, zero hard-coded dimensions) at their own positions on an exact SAT rigid-body solver.

saccade.html:  Processes live webcam video on the GPU into a foveated view: a small region around the fixation point stays sharp while the periphery is progressively blurred. The fixation point jumps at random intervals (microsaccades and large saccades), mimicking eye movement. An optional cortical-magnification overlay shows a log-polar remap with a transient channel that fades when the scene is still. Gaze mode uses WebGazer.js to follow where you look on screen.

