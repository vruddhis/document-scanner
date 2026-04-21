import numpy as np
from PIL import Image

def get_cdf(image_array):
    hist, _ = np.histogram(image_array.flatten(), 256, [0,256])
    cdf = hist.cumsum()
    cdf_normalized = cdf / (cdf.max() if cdf.max() > 0 else 1)
    return cdf_normalized

def histogram_specification(source, target):
    src_cdf = get_cdf(source)
    tgt_cdf = get_cdf(target)
    
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(tgt_cdf - src_cdf[i])
        lut[i] = diff.argmin()
    return lut[source]

def apply_style(source_path, style_path, output_path):
    src_img = Image.open(source_path)
    style_img = Image.open(style_path)

    src_arr = np.array(src_img)
    style_arr = np.array(style_img)

    if len(src_arr.shape) == 3:
        result = np.zeros_like(src_arr)
        for i in range(3):  
            result[:,:,i] = histogram_specification(src_arr[:,:,i], style_arr[:,:,i])
    else:
        result = histogram_specification(src_arr, style_arr)
    
    Image.fromarray(result).save(output_path)


apply_style('sample.jpg', 'sepia.jpeg', 'output_sepia.jpg')