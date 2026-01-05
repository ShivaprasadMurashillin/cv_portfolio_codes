"""
Polygon Drawing Module for Image Segmentation
Allows users to draw polygons by clicking points that connect together
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


class PolygonDrawer:
    """
    Interactive polygon drawing tool.
    
    Features:
    - Click to add points (appear as small dots)
    - Points automatically connect with lines
    - Real-time visualization of polygon
    - Complete polygon by clicking near the first point or pressing ENTER
    - Right-click to complete current polygon and start new one
    - Undo last point with 'z' key
    - Clear all points with 'c' key
    - Cancel drawing with ESC key
    """
    
    def __init__(self, image: np.ndarray, title: str = "Draw Polygons - Left click to add points, Right click to finish polygon, ENTER to finish all, z to undo, c to clear, ESC to cancel"):
        """
        Initialize polygon drawer
        
        Args:
            image: Input image (BGR format for OpenCV)
            title: Window title
        """
        self.image = image.copy()
        self.original_image = image.copy()
        self.title = title
        self.current_points: List[Tuple[int, int]] = []
        self.completed_polygons: List[List[Tuple[int, int]]] = []
        self.polygon_closed = False
        self.cancelled = False
        
        # Visual parameters
        self.point_radius = 5
        self.point_color = (0, 255, 0)  # Green
        self.line_color = (0, 255, 255)  # Cyan
        self.completion_color = (0, 255, 0)  # Green for completed polygon
        self.line_thickness = 2
        self.circle_thickness = -1  # Filled circle
        
    def on_mouse(self, event, x: int, y: int, flags, param):
        """Mouse event callback for drawing"""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if clicking near first point to close polygon
            if len(self.current_points) > 2:
                dist_to_first = np.sqrt((x - self.current_points[0][0])**2 + (y - self.current_points[0][1])**2)
                if dist_to_first < 15:  # Snap distance
                    self._complete_current_polygon()
                    self.draw_polygon()
                    cv2.imshow(self.title, self.image)
                    return
            
            # Add new point
            self.current_points.append((x, y))
            self.draw_polygon()
            cv2.imshow(self.title, self.image)
            
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right-click to complete current polygon and start new one
            if len(self.current_points) >= 3:
                self._complete_current_polygon()
                print(f"  [COMPLETE] Polygon {len(self.completed_polygons)} created with {len(self.current_points)} points")
                self.current_points = []  # Start fresh for next polygon
                self.draw_polygon()
                cv2.imshow(self.title, self.image)
            else:
                print("  [INFO] Need at least 3 points to complete a polygon")
            
    def _complete_current_polygon(self):
        """Complete the current polygon and add it to completed list"""
        if len(self.current_points) >= 3:
            self.completed_polygons.append(self.current_points.copy())
            self.current_points = []
    
    def draw_polygon(self):
        """Redraw all polygons with current points"""
        self.image = self.original_image.copy()
        
        # Colors for different completed polygons
        polygon_colors = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue  
            (0, 0, 255),    # Red
            (0, 255, 255),  # Cyan
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Yellow
        ]
        
        # Draw completed polygons
        for poly_idx, points in enumerate(self.completed_polygons):
            color = polygon_colors[poly_idx % len(polygon_colors)]
            
            # Draw lines connecting points
            for i in range(len(points)):
                cv2.line(self.image, points[i], points[(i + 1) % len(points)], 
                        color, self.line_thickness)
            
            # Draw all points as circles
            for i, point in enumerate(points):
                cv2.circle(self.image, point, self.point_radius, color, self.circle_thickness)
                
                # Add point number label
                cv2.putText(self.image, f"{poly_idx+1}.{i + 1}", 
                           (point[0] + 10, point[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw current polygon in progress
        if self.current_points:
            # Draw lines connecting current points
            for i in range(len(self.current_points) - 1):
                cv2.line(self.image, self.current_points[i], self.current_points[i + 1], 
                        self.line_color, self.line_thickness)
            
            # Draw closing line if polygon is complete
            if self.polygon_closed and len(self.current_points) > 2:
                cv2.line(self.image, self.current_points[-1], self.current_points[0], 
                        self.completion_color, self.line_thickness)
            
            # Draw all current points as circles
            for i, point in enumerate(self.current_points):
                # First point in red, others in green
                color = (0, 0, 255) if i == 0 else (0, 255, 0)
                cv2.circle(self.image, point, self.point_radius, color, self.circle_thickness)
                
                # Add point number label
                cv2.putText(self.image, str(i + 1), 
                           (point[0] + 10, point[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw instructions
        h, w = self.image.shape[:2]
        instructions = [
            f"Polygons: {len(self.completed_polygons)} | Current points: {len(self.current_points)}",
            "Left click: add points",
            "Right click: finish polygon & start new",
            "ENTER: finish all polygons",
            "z: undo, c: clear current, ESC: cancel"
        ]
    def draw_interactive(self) -> Optional[List[np.ndarray]]:
        """
        Interactive drawing mode - draw multiple polygons
        
        Returns:
            List of binary masks for each polygon, or None if cancelled
        """
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, 1000, 800)
        cv2.setMouseCallback(self.title, self.on_mouse)
        
        print("\n[POLYGON DRAWING]")
        print("  • Left click to add points")
        print("  • Right click to complete current polygon and start new one")
        print("  • Move cursor to preview lines")
        print("  • ENTER to finish all polygons")
        print("  • 'z' to undo last point")
        print("  • 'c' to clear current points")
        print("  • ESC to cancel")
        
        self.draw_polygon()
        cv2.imshow(self.title, self.image)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                print("  [CANCELLED] Polygon drawing cancelled")
                self.cancelled = True
                cv2.destroyAllWindows()
                return None
            
            elif key == 13:  # ENTER
                # Complete current polygon if it has enough points
                if len(self.current_points) >= 3:
                    self._complete_current_polygon()
                    print(f"  [COMPLETE] Final polygon created with {len(self.current_points)} points")
                
                if self.completed_polygons:
                    print(f"  [FINISHED] Created {len(self.completed_polygons)} polygons")
                    break
                else:
                    print("  [ERROR] No polygons completed!")
                    continue
            
            elif key == ord('z'):  # Undo
                if self.current_points:
                    removed = self.current_points.pop()
                    print(f"  [UNDO] Removed point at {removed}")
                    self.draw_polygon()
                    cv2.imshow(self.title, self.image)
                else:
                    print("  [INFO] No points to undo")
            
            elif key == ord('c'):  # Clear current
                if self.current_points:
                    self.current_points = []
                    print("  [CLEAR] Current points cleared")
                    self.draw_polygon()
                    cv2.imshow(self.title, self.image)
                else:
                    print("  [INFO] No current points to clear")
        
        cv2.destroyAllWindows()
        
        # Create masks for all completed polygons
        if self.completed_polygons:
            masks = []
            for points in self.completed_polygons:
                mask = self._create_mask_from_points(points)
                masks.append(mask)
            return masks
        
        return None
    
    def _create_mask(self) -> np.ndarray:
        """Create binary mask from current points (for backward compatibility)"""
        return self._create_mask_from_points(self.current_points)
    
    def _create_mask_from_points(self, points: List[Tuple[int, int]]) -> np.ndarray:
        """Create binary mask from polygon points"""
        h, w = self.original_image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if len(points) < 3:
            return mask
        
        # Convert points to numpy array
        points_array = np.array(points, dtype=np.int32)
        
        # Fill polygon
        cv2.fillPoly(mask, [points_array], 1)
        
        return mask.astype(bool)
    
    def get_points(self) -> List[List[Tuple[int, int]]]:
        """Get all polygon points"""
        return self.completed_polygons.copy()
    
    def get_current_points(self) -> List[Tuple[int, int]]:
        """Get current polygon points being drawn"""
        return self.current_points.copy()
    
    @staticmethod
    def points_to_mask(points: List[Tuple[int, int]], image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Convert polygon points to binary mask
        
        Args:
            points: List of (x, y) coordinates
            image_shape: (height, width) of the output mask
        
        Returns:
            Binary mask
        """
        if len(points) < 3:
            return np.zeros(image_shape, dtype=bool)
        
        mask = np.zeros(image_shape, dtype=np.uint8)
        points_array = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points_array], 1)
        
        return mask.astype(bool)
    
    @staticmethod
    def visualize_polygon(image: np.ndarray, mask: np.ndarray, 
                         overlay_color: Tuple[int, int, int] = (0, 255, 0),
                         alpha: float = 0.5) -> np.ndarray:
        """
        Overlay polygon mask on image
        
        Args:
            image: Original image
            mask: Binary polygon mask
            overlay_color: BGR color for overlay
            alpha: Transparency (0-1)
        
        Returns:
            Image with overlay
        """
        result = image.copy()
        overlay = image.copy()
        
        # Apply color to mask
        mask_colored = overlay.copy()
        mask_colored[mask > 0] = overlay_color
        
        # Blend
        result = cv2.addWeighted(image, 1 - alpha, mask_colored, alpha, 0)
        
        return result


def draw_polygon_annotation(image_path: str) -> Optional[List[np.ndarray]]:
    """
    Main function to draw polygon annotation on an image
    
    Args:
        image_path: Path to the image file
    
    Returns:
        List of binary masks for each polygon drawn, or None if cancelled
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not load image: {image_path}")
        return None
    
    # Create polygon drawer
    drawer = PolygonDrawer(image, title="Draw Multiple Polygons - Left click: add points, Right click: finish polygon, ENTER: finish all")
    
    # Draw interactively
    masks = drawer.draw_interactive()
    
    if masks:
        # Visualize result with all polygons
        result = image.copy()
        colors = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (0, 255, 255),  # Cyan
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Yellow
        ]
        
        for i, mask in enumerate(masks):
            color = colors[i % len(colors)]
            overlay = image.copy()
            overlay[mask > 0] = color
            result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
        
        cv2.imshow("All Polygon Results", result)
        cv2.waitKey(3000)
        cv2.destroyAllWindows()
    
    return masks


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        masks = draw_polygon_annotation(image_path)
        if masks:
            print(f"[OK] {len(masks)} polygon masks created")
            for i, mask in enumerate(masks):
                print(f"[OK] Mask {i+1}: {mask.shape} with {np.sum(mask)} pixels")
    else:
        print("Usage: python polygon_drawing.py <image_path>")
