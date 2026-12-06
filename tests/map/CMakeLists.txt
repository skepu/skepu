# [skip-hybrid]: the hybrid backends have no slice proxies; the strided cases fail on them (they ran OpenMP before the backend was chosen when the program starts)
skepu_add_test(map_features)
