import numpy as np
import cv2

def compute_transition_matrix(diffs, T):
    diffs = np.clip(diffs, -T, T)
    matrix = np.zeros((2*T + 1, 2*T + 1), dtype=np.float64)
    indices = diffs + T
    
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1] - 1):
            matrix[indices[i, j], indices[i, j + 1]] += 1
            
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1 
    return (matrix / row_sums).flatten()

def extract_srm_features(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: 
        return None

    # THE CHAMPION FIX: Re-enabling the 256x256 targeted crime-scene crop
    h, w = img.shape
    crop_size = min(256, h, w)
    img = img[0:crop_size, 0:crop_size].astype(np.int16)

    T = 4 

    diff_h = np.diff(img, axis=1)
    markov_h = compute_transition_matrix(diff_h, T)

    diff_v = np.diff(img, axis=0)
    markov_v = compute_transition_matrix(diff_v, T)

    return np.concatenate((markov_h, markov_v))