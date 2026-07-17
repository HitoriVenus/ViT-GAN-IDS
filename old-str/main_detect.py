import numpy as np

errors = np.array(errors)

threshold = errors.mean() + 3 * errors.std()

print(threshold)