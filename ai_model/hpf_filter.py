import cv2
import numpy as np
import os

def apply_hpf(image_path, output_path=None):
    """
    SOTA PIVOT: Bit-Plane Extractor
    Instead of a High-Pass Filter, this mathematically isolates the 
    0th bit (LSB) of the blue channel to expose raw steganographic entropy.
    """
    # 1. Load the full color image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Error: Could not load image at {image_path}")

    # 2. Isolate the Blue Channel (where our malware lives)
    blue_channel = img[:, :, 0]

    # 3. 🔥 THE INNOVATION: Bitwise AND operation 🔥
    # This mathematical operation compares every pixel to '1'. 
    # It completely deletes bits 1-7, leaving ONLY the 0th bit (1 or 0).
    lsb_plane = cv2.bitwise_and(blue_channel, 1)

    # 4. Multiply by 255 so the AI sees it as stark Black (0) and White (255)
    entropy_map = lsb_plane * 255
    entropy_map = np.uint8(entropy_map)

    # 5. Save if an output path is provided
    if output_path:
        cv2.imwrite(output_path, entropy_map)
        
    return entropy_map

# --- TESTING THE EXTRACTOR ---
if __name__ == "__main__":
    # Let's test this to see the visual difference!
    # Ensure these paths point to real files in your folders
    clean = "data/cover_images/" + os.listdir("data/cover_images")[0]
    infected = "data/stego_images/" + os.listdir("data/stego_images")[0]
    
    apply_hpf(clean, "bitplane_clean.png")
    apply_hpf(infected, "bitplane_infected.png")
    print("Bit-Planes extracted! Look at bitplane_clean.png and bitplane_infected.png in your folder.")