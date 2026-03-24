import cv2

# Import our math algorithm
from core.bresenham import get_bresenham_line

def decode_image(image_path, start_pos, end_pos):
    """
    Scans an image along a Bresenham path to extract hidden LSB data.
    """
    # 1. Load the infected image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Error: Could not load image at {image_path}")
        
    # 2. Re-calculate the exact same jagged path
    path = get_bresenham_line(start_pos[0], start_pos[1], end_pos[0], end_pos[1])
    
    print("Scanning Bresenham path for hidden data...")
    
    binary_data = ""
    secret_message = ""
    
    # 3. Walk the path and extract the bits
    for x, y in path:
        # Extract the Blue channel value
        blue_val = int(image[y, x][0])
        
        # BITWISE MAGIC: Get the Least Significant Bit using '& 1'
        # Example: 143 (10001111) & 1 = 1.  142 (10001110) & 1 = 0.
        extracted_bit = blue_val & 1
        binary_data += str(extracted_bit)
        
        # Every 8 bits (1 byte) equals one character
        if len(binary_data) == 8:
            # Convert the 8 bits into a standard text letter
            char = chr(int(binary_data, 2))
            secret_message += char
            binary_data = "" # Reset the binary string for the next letter
            
            # 4. Security Check: Did we hit our secret delimiter '#####'?
            if secret_message.endswith("#####"):
                # Stop reading and remove the delimiter from the final output
                return secret_message[:-5]
                
    return "Error: Delimiter not found. Are you sure this image is infected?"

# --- TESTING THE EXTRACTOR ---
if __name__ == "__main__":
    # We must use the EXACT same coordinates we used to hide the data
    target_image = "infected_stego.png"
    start_coordinate = (10, 10)
    end_coordinate = (400, 480) 
    
    print("--- FORENSIC AUDITOR INITIATED ---")
    try:
        extracted_payload = decode_image(target_image, start_coordinate, end_coordinate)
        print(f"\n[!] CRITICAL ALERT: Hidden Payload Detected!")
        print(f"[-] Decrypted Message: {extracted_payload}\n")
    except Exception as e:
        print(e)