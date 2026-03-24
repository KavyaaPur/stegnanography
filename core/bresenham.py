# core/bresenham.py

def get_bresenham_line(x0, y0, x1, y1):
    """
    Generates the pixel coordinates for a line between two points
    using Bresenham's Line Algorithm. 
    
    This uses integer arithmetic for high-speed calculation, perfect 
    for image processing.
    """
    points = []
    
    # Calculate differences
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    
    # Determine the direction of the step (+1 or -1)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    
    # Initialize the error term
    err = dx - dy

    while True:
        # Add the current pixel coordinate to our secret path
        points.append((x0, y0))
        
        # If we reached the final pixel, break the loop
        if x0 == x1 and y0 == y1:
            break
            
        # Calculate the next pixel based on the error term
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy

    return points

# --- TESTING THE ALGORITHM ---
if __name__ == "__main__":
    # Let's test it by calculating a path from pixel (1,1) to pixel (8,5)
    start_x, start_y = 1, 1
    end_x, end_y = 8, 5
    
    secret_path = get_bresenham_line(start_x, start_y, end_x, end_y)
    
    print(f"Path generated from ({start_x}, {start_y}) to ({end_x}, {end_y}):")
    print(f"Total pixels in path: {len(secret_path)}")
    print("Coordinates:")
    for point in secret_path:
        print(point)