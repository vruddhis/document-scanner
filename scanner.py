import numpy as np
from PIL import Image

def grayscale(pixels):
    return np.dot(pixels[...,:3], [0.299, 0.587, 0.114]).astype(np.uint8)

def contrast_stretch(image_array):
    min_val = np.min(image_array)
    max_val = np.max(image_array)
    # Formula: (Pixel - Min) * (DesiredRange / CurrentRange)
    stretched = (image_array - min_val) * (255.0 / (max_val - min_val))
    return stretched.astype(np.uint8)

def otsu_threshold(image_array):
    hist, _ = np.histogram(image_array, bins=256, range=(0, 256))
    total_pixels = image_array.size
    max_variance, best_threshold = 0, 0
    
    sum_all = np.dot(np.arange(256), hist)
    w_bg, sum_bg = 0, 0
    
    for T in range(256):
        w_bg += hist[T]
        if w_bg == 0: continue
        w_fg = total_pixels - w_bg
        if w_fg == 0: break 
        
        sum_bg += T * hist[T]
        m_bg = sum_bg / w_bg
        m_fg = (sum_all - sum_bg) / w_fg
        
        #foreground background variance
        variance = w_bg * w_fg * (m_bg - m_fg)**2
        if variance > max_variance:
            max_variance = variance
            best_threshold = T
            
    return (image_array > best_threshold).astype(np.uint8) * 255


def filter_vivid_color(color_pixels):
    #contrast for each channel
    output = np.zeros_like(color_pixels)
    for i in range(3): 
        output[:,:,i] = contrast_stretch(color_pixels[:,:,i])
    return output

def filter_bw_scan(gray_pixels):
    enhanced = contrast_stretch(gray_pixels)
    return otsu_threshold(enhanced)


def run_scanner(image_path):
    color_img = np.array(Image.open(image_path))
    gray_img = grayscale(color_img)
    
    vivid = filter_vivid_color(color_img)
    bw_scan = filter_bw_scan(gray_img)
    
    Image.fromarray(vivid).save("vivid_filter.jpg")
    Image.fromarray(bw_scan).save("bw_filter.jpg")
    print("Filters applied: vivid_filter.jpg and bw_filter.jpg created.")

run_scanner('image.jpg')