"""
Polygon-based Ground Truth Annotation Module
Integrates polygon drawing with the CV pipeline for IoU calculation
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from polygon_drawing import PolygonDrawer


class PolygonGroundTruth:
    """
    Interactive polygon drawing for ground truth annotation in IoU evaluation
    """
    
    def __init__(self, image_path: str, target_name: str = None):
        """
        Initialize polygon ground truth drawer
        
        Args:
            image_path: Path to the image file
            target_name: Name of the target object being annotated (for display)
        """
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        self.image_shape = self.image.shape
        self.polygon_mask = None
        self.target_name = target_name or "Object"
    
    def draw_ground_truth_polygon(self) -> Optional[np.ndarray]:
        """
        Interactive polygon drawing for ground truth
        
        Returns:
            Binary mask of the drawn polygon
        """
        print("\n" + "="*60)
        print(f"🎨 ANNOTATION: Polygon for '{self.target_name.upper()}'")
        print("="*60)
        print("\nInstructions:")
        print("  1. Click on the image to add points around the object")
        print("  2. Points will be automatically connected with lines")
        print("  3. Press ENTER when done to complete the polygon")
        print("  4. Or click near the first point to close the polygon")
        print("\nShortcuts:")
        print("  • 'z' : Undo (remove last point)")
        print("  • 'c' : Clear all points")
        print("  • 'ESC' : Cancel annotation")
        
        # Create drawer with target name in title
        title = f"Draw Polygon for '{self.target_name}' - Click to add points, ENTER to finish"
        drawer = PolygonDrawer(self.image, title=title)
        
        # Draw interactively
        masks = drawer.draw_interactive()
        
        if masks is None or len(masks) == 0:
            return None
        
        # For ground truth, use the first (or only) polygon
        mask = masks[0]
        
        # Store mask
        self.polygon_mask = mask
        
        # Show preview
        result = PolygonDrawer.visualize_polygon(self.image, mask, 
                                               overlay_color=(0, 255, 0),
                                               alpha=0.5)
        
        print(f"\n[OK] Polygon mask created!")
        print(f"[OK] Points: {len(drawer.get_points()[0])}")
        print(f"[OK] Mask area: {np.sum(mask)} pixels / {mask.size} total")
        print(f"[OK] Coverage: {(np.sum(mask) / mask.size * 100):.2f}%")
        
        # Show for 2 seconds
        cv2.imshow("Ground Truth Preview", result)
        cv2.waitKey(2000)
        cv2.destroyAllWindows()
        
        return mask
    
    def get_mask(self) -> Optional[np.ndarray]:
        """Get the ground truth mask"""
        return self.polygon_mask
    
    @staticmethod
    def calculate_polygon_iou(pred_mask: np.ndarray, gt_polygon_mask: np.ndarray) -> float:
        """
        Calculate IoU between predicted mask and ground truth polygon
        
        Args:
            pred_mask: Predicted segmentation mask
            gt_polygon_mask: Ground truth polygon mask
        
        Returns:
            IoU score (0-1)
        """
        # Ensure both masks are boolean
        pred_mask = pred_mask.astype(bool)
        gt_polygon_mask = gt_polygon_mask.astype(bool)
        
        # Calculate intersection and union
        intersection = np.logical_and(pred_mask, gt_polygon_mask)
        union = np.logical_or(pred_mask, gt_polygon_mask)
        
        union_sum = np.sum(union)
        if union_sum == 0:
            return 0.0
        
        iou = np.sum(intersection) / union_sum
        return float(iou)
    
    @staticmethod
    def calculate_polygon_metrics(pred_mask: np.ndarray, gt_polygon_mask: np.ndarray) -> dict:
        """
        Calculate detailed metrics between predicted mask and polygon
        
        Args:
            pred_mask: Predicted segmentation mask
            gt_polygon_mask: Ground truth polygon mask
        
        Returns:
            Dictionary with IoU and other metrics
        """
        pred_mask = pred_mask.astype(bool)
        gt_mask = gt_polygon_mask.astype(bool)
        
        # Basic metrics
        intersection = np.logical_and(pred_mask, gt_mask)
        union = np.logical_or(pred_mask, gt_mask)
        
        union_sum = np.sum(union)
        intersection_sum = np.sum(intersection)
        
        # IoU
        iou = intersection_sum / union_sum if union_sum > 0 else 0.0
        
        # Precision and Recall
        pred_sum = np.sum(pred_mask)
        gt_sum = np.sum(gt_mask)
        
        precision = intersection_sum / pred_sum if pred_sum > 0 else 0.0
        recall = intersection_sum / gt_sum if gt_sum > 0 else 0.0
        
        # F1 Score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'iou': float(iou),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'intersection_pixels': int(intersection_sum),
            'union_pixels': int(union_sum),
            'predicted_pixels': int(pred_sum),
            'ground_truth_pixels': int(gt_sum)
        }


def get_ground_truth_polygon(image_path: str) -> Optional[np.ndarray]:
    """
    Main function to get ground truth polygon
    
    Args:
        image_path: Path to the image
    
    Returns:
        Binary polygon mask or None if cancelled
    """
    try:
        gt = PolygonGroundTruth(image_path)
        return gt.draw_ground_truth_polygon()
    except Exception as e:
        print(f"[ERROR] Failed to create polygon ground truth: {e}")
        return None


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        mask = get_ground_truth_polygon(image_path)
        if mask is not None:
            print(f"\nGround truth polygon saved!")
            # Example: Save mask to file
            # np.save("gt_polygon.npy", mask)
    else:
        print("Usage: python polygon_ground_truth.py <image_path>")
