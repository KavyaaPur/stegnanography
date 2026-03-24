import cv2
import numpy as np

def generate_power_spectrum(image_path, output_path=None):
    """
    Translates an image from the Spatial Domain (pixels) to the 
    Frequency Domain (waves) using a Fast Fourier Transform (FFT).
    """
    # 1. Load in grayscale (we only care about structure, not color)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Error: Could not load image at {image_path}")

    # 2. Perform the Fast Fourier Transform (FFT)
    f_transform = np.fft.fft2(img)
    
    # 3. Shift the zero-frequency (low frequencies) to the center of the image
    f_shift = np.fft.fftshift(f_transform)
    
    # 4. Calculate the magnitude spectrum
    # We use a logarithmic scale (20 * log) because frequency spikes can be massive
    # Adding +1 prevents log(0) math errors
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    
    # 5. Normalize the array to an 8-bit image format (0-255) so we can look at it
    magnitude_normalized = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)
    magnitude_img = np.uint8(magnitude_normalized)

    # 6. Save the output if a path is provided
    if output_path:
        cv2.imwrite(output_path, magnitude_img)

    return magnitude_img

# --- TESTING THE FREQUENCY RADAR ---
if __name__ == "__main__":
    # Test this on one of your existing clean images
    test_image = "data/cover_images/image1.jpg" # Change to an image you actually have
    output_scan = "frequency_radar_scan.png"
    
    print("Initiating Fast Fourier Transform...")
    try:
        generate_power_spectrum(test_image, output_scan)
        print(f"Success! Frequency Power Spectrum saved to: {output_scan}")
        print("Open it in VS Code. It will look like a glowing starburst or radar signature!")
    except Exception as e:
        print(f"Error: {e}")