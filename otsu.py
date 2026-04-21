import numpy as np
from PIL import Image

def otsu(image_array):

    hist, _ = np.histogram(image_array, bins=256, range=(0, 256))
    
    total_pixels = image_array.size
    max_variance = 0
    best_threshold = 0
    

    for T in range(256):
        #splitting to background and foreground pixels
        weight_bg = np.sum(hist[:T]) / total_pixels
        weight_fg = np.sum(hist[T:]) / total_pixels
        
        if weight_bg == 0 or weight_fg == 0:
            continue
            
        # average intensity
        mean_bg = np.sum(np.arange(T) * hist[:T]) / np.sum(hist[:T])
        mean_fg = np.sum(np.arange(T, 256) * hist[T:]) / np.sum(hist[T:])
        
        variance = weight_bg * weight_fg * (mean_bg - mean_fg)**2
        
        if variance > max_variance:
            max_variance = variance
            best_threshold = T
            
    print(f"Optimal threshold found: {best_threshold}")
    
    return (image_array > best_threshold).astype(np.uint8) * 255


img = Image.open(image.jpg).convert('L')
gray = np.array(img)
output = otsu(gray)
Image.fromarray(output).show()

