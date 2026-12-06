# The MapOverlap and MapPool tests; tests that run on the same backends share a program.

# Fundamentals of MapOverlap 2D and 4D, with expanding edges, indexed and tuple user functions
skepu_add_test(mapoverlap_basic)

# MapOverlap 1D (also rows and columns), 2D, 3D and 4D with the edge modes, the overlaps and the checks of the arguments
skepu_add_test(mapoverlap_new)

# The mirror mode (edge mode None, input of the size of the output) of MapOverlap 1D to 4D, the edge modes of 2D, the update modes, the in
# place calls and the edge modes on inputs that are small against the overlap or the output

# The mirror mode is not implemented for the hybrid backends (the call stops with an error). MapOverlap2D is not implemented for the
# hybrid backend, and the hybrid backends ignore the update modes (the test fails on hybrid OpenCL).
skepu_add_test(mapoverlap_edges EXCLUDE hybrid_opencl hybrid_cuda)

# MapPool of one to four dimensions; [skip-hybrid]: the cases that fail on the hybrid backends (they ran OpenMP before the backend was chosen when the program starts)
skepu_add_test(mappool)

# default values; MapOverlap 1D on lines longer than a thread block ([skip-hybrid]: a Matrix column access is out of bounds); the block within the work-group limit and the local memory of a GPU
skepu_add_test(mapoverlap_misc)
