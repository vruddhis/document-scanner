import numpy as np
from PIL import Image

def fft_filter(image_array):
    f_transform = np.fft.fft2(image_array)
    
    f_shift = np.fft.fftshift(f_transform)
    rows, cols = image_array.shape
    crow, ccol = rows // 2, cols // 2  
    
    mask = np.ones((rows, cols), np.uint8)
    r = 30  

    center_area = (np.arange(rows)[:, None] - crow)**2 + (np.arange(cols) - ccol)**2 <= r**2
    mask[center_area] = 0

    f_filtered = f_shift * mask
    
    f_ishift = np.fft.ifftshift(f_filtered)
    img_back = np.fft.ifft2(f_ishift)
    
    img_back = np.abs(img_back)
    
    img_back = ((img_back - img_back.min()) / (img_back.max() - img_back.min()) * 255).astype(np.uint8)
    
    return img_back, 20 * np.log(np.abs(f_shift) + 1) 

def main(path):

    img = Image.open(path).convert('L')
    gray = np.array(img)

    filtered_img, spectrum = fft_filter(gray)

    Image.fromarray(filtered_img).save("fft low pass filter.jpg")

main('image.jpg')