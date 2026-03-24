import cv2
import numpy as np

# Import the math algorithm we wrote in Step 1
from core.bresenham import get_bresenham_line

def text_to_binary(message):
    """Converts a text string into a binary string (1s and 0s)."""
    return ''.join([format(ord(char), "08b") for char in message])

def encode_image(image_path, secret_message, start_pos, end_pos, output_path):
    """
    Hides a secret message inside an image along a mathematically generated path.
    """
    # 1. Load the cover image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Error: Could not load image at {image_path}")
        
    # 2. Append a delimiter ('#####') so the decoder knows where the message ends
    secret_message += "#####" 
    binary_data = text_to_binary(secret_message)
    data_len = len(binary_data)
    
    # 3. Calculate the jagged path using our Bresenham algorithm
    path = get_bresenham_line(start_pos[0], start_pos[1], end_pos[0], end_pos[1])
    
    # 4. Security Check: Is the path long enough to hold the data?
    if len(path) < data_len:
        raise ValueError(f"Path too short! Path has {len(path)} pixels, but message needs {data_len} pixels.")
        
    # 5. Inject the data into the image
    encoded_image = image.copy()
    data_index = 0
    
    print(f"Hiding {data_len} bits of data along the Bresenham path...")
    
    for x, y in path:
        if data_index < data_len:
            # OpenCV stores pixels as [y, x] in BGR format (Blue, Green, Red)
            # We will hide our data in the Blue channel (index 0)
            pixel = encoded_image[y, x] 
            
            # Grab the current bit from our secret message
            secret_bit = int(binary_data[data_index])
            
            # BITWISE MAGIC: 
            # (pixel[0] & ~1) clears the very last bit of the blue color.
            # (| secret_bit) inserts our secret bit in its place.
            pixel[0] = (pixel[0] & 254) | secret_bit 
            
            # Update the pixel in the image
            encoded_image[y, x] = pixel
            data_index += 1
        else:
            break # All data is hidden!
            
    # 6. Save the new infected image
    # CRITICAL: We MUST save as .png. JPEG compression will destroy the hidden bits!
    cv2.imwrite(output_path, encoded_image)
    print(f"Success! Stego-image saved to {output_path}")
    return True

# --- TESTING THE INJECTOR ---
if __name__ == "__main__":
    # Create a dummy image to test with if you don't have one
    # This creates a solid black 500x500 image
    test_image_path = "test_cover.png"
    cv2.imwrite(test_image_path, np.zeros((500, 500, 3), dtype=np.uint8))
    
    # Parameters for our test
    message_to_hide = "ZENHACK_CLASSIFIED_PAYLOAD_READY"
    start_coordinate = (10, 10)
    end_coordinate = (400, 480) # A long diagonal path
    output_image = "infected_stego.png"
    
    # Run the encoder
    try:
        encode_image(test_image_path, message_to_hide, start_coordinate, end_coordinate, output_image)
    except Exception as e:
        print(e)