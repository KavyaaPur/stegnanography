import os
import random
import string
import cv2

# Import your custom Bresenham injector
from core.lsb_injector import encode_image

def generate_random_payload(length):
    """Generates a random string of text to act as the hidden payload."""
    letters = string.ascii_letters + string.digits
    return ''.join(random.choice(letters) for _ in range(length))

def inject_standard_sequential_lsb(image_path, payload, output_path):
    """
    Simulates industry-standard steganography.
    Hides data sequentially starting from pixel (0,0) straight across.
    """
    img = cv2.imread(image_path)
    if img is None: return False
    
    payload += "#####" # Add delimiter
    binary_data = ''.join([format(ord(char), "08b") for char in payload])
    data_len = len(binary_data)
    
    data_index = 0
    h, w, _ = img.shape
    
    # Inject straight across the top rows
    for y in range(h):
        for x in range(w):
            if data_index < data_len:
                pixel = img[y, x]
                secret_bit = int(binary_data[data_index])
                # Standard LSB math
                pixel[0] = (int(pixel[0]) & 254) | secret_bit
                img[y, x] = pixel
                data_index += 1
            else:
                cv2.imwrite(output_path, img)
                return True
    return False

def generate_dataset():
    input_dir = "data/cover_images"
    output_dir = "data/stego_images"

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    images = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.pgm' ,'.jpg', '.jpeg'))]

    if not images:
        print(f"\n[!] ERROR: No images found in '{input_dir}'.")
        return

    print(f"Found {len(images)} clean images. Initiating DUAL-THREAT dataset generation...\n")

    for img_name in images:
        input_path = os.path.join(input_dir, img_name)
        base_name = os.path.splitext(img_name)[0]
        output_path = os.path.join(output_dir, f"{base_name}_infected.png")

        img = cv2.imread(input_path)
        if img is None: continue
        h, w, _ = img.shape
        
        # Calculate maximum safe payload size
        path_length = max(w, h)
        max_safe_chars = max(1, (path_length // 8) - 6)
        
        # 🔥 THE FIX: OVERDRIVE INFECTION 🔥
        # We removed the randomizer. Every image now gets the MAXIMUM possible payload.
        payload = generate_random_payload(max_safe_chars)

        # The Coin Flip: 50% chance of standard stego, 50% chance of your custom math
        if random.choice(["standard", "bresenham"]) == "standard":
            try:
                inject_standard_sequential_lsb(input_path, payload, output_path)
                print(f"✅ Infected (STANDARD OVERDRIVE): {img_name}")
            except Exception as e:
                print(f"❌ Failed on {img_name}: {e}")
        else:
            try:
                # Custom Bresenham Injection
                encode_image(input_path, payload, (5, 5), (w-5, h-5), output_path)
                print(f"✅ Infected (BRESENHAM OVERDRIVE): {img_name}")
            except Exception as e:
                print(f"❌ Failed on {img_name}: {e}")
            
    print("\n--- DATASET GENERATION COMPLETE ---")

if __name__ == "__main__":
    generate_dataset()