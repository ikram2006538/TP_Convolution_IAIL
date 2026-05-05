import numpy as np
import cv2

def convolve_channel(image, kernel):
    h_img, w_img = image.shape
    h_k, w_k = kernel.shape
    pad_h, pad_w = h_k // 2, w_k // 2
    
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros_like(image, dtype=np.float32)
    
    for i in range(h_img):
        for j in range(w_img):
            region = padded[i:i+h_k, j:j+w_k]
            output[i,j] = np.sum(region * kernel)
    
    return output

def apply_convolution(image, kernel):
    if len(image.shape) == 3:
        result = np.zeros_like(image, dtype=np.float32)
        for c in range(image.shape[2]):
            result[:,:,c] = convolve_channel(image[:,:,c], kernel)
    else:
        result = convolve_channel(image, kernel)
    return np.clip(result, 0, 255).astype(np.uint8)

def load_image(path, gray=False):
    if gray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return img
    else:
        img = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)