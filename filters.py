import numpy as np

def get_all_filters():
    blur_3 = np.ones((3,3), dtype=np.float32) / 9.0
    sobel_h = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    sobel_v = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
    sharpen = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)
    laplacian = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float32)
    edge = np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], dtype=np.float32)
    
    blur_5 = np.ones((5,5), dtype=np.float32) / 25.0
    blur_7 = np.ones((7,7), dtype=np.float32) / 49.0
    
    np.random.seed(42)
    random_3 = np.random.randn(3,3).astype(np.float32)
    random_3 = random_3 / (np.sum(np.abs(random_3)) + 1e-8)
    
    filters = {
        "Blur 3x3": blur_3,
        "Sobel Horizontal": sobel_h,
        "Sobel Vertical": sobel_v,
        "Sharpen": sharpen,
        "Laplacian": laplacian,
        "Edge Detection": edge,
        "Blur 5x5": blur_5,
        "Blur 7x7": blur_7,
        "Random 3x3": random_3
    }
    return filters