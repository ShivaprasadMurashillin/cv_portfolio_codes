import cv2
import numpy as np
from collections import deque

class ObjectDetectorTracker:
    
    def __init__(self, video_source=0):
        self.cap = cv2.VideoCapture(video_source)
        
        # LK tracker params
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Feature detection params
        self.feature_params = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )
        
        # tracking stuff
        self.tracks = []
        self.track_len = 10
        self.detect_interval = 5
        self.frame_idx = 0
        
        self.colors = np.random.randint(0, 255, (100, 3))
        
        # background subtraction
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=50,
            detectShadows=False
        )
        
        self.prev_frame = None
        self.prev_gray = None
        self.prev_points = None
        
    def detect_objects_bg_subtraction(self, frame):
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # frame difference
        motion_mask = np.zeros_like(gray_frame)
        if self.prev_frame is not None:
            diff = cv2.absdiff(self.prev_frame, gray_frame)
            _, motion_mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
        
        # background subtraction
        bg_mask = self.bg_subtractor.apply(frame)
        _, bg_mask = cv2.threshold(bg_mask, 128, 255, cv2.THRESH_BINARY)
        
        # combine masks
        if self.prev_frame is not None:
            combined_mask = cv2.bitwise_or(motion_mask, bg_mask)
        else:
            combined_mask = bg_mask
        
        # cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        self.prev_frame = gray_frame.copy()
        
        contours, _ = cv2.findContours(
            combined_mask, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        detected_objects = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 300:
                x, y, w, h = cv2.boundingRect(contour)
                
                if h > 30 and w > 10:
                    if h > w:
                        detected_objects.append((x, y, w, h))
                    elif area > 1000:
                        aspect_ratio = float(w) / float(h)
                        if aspect_ratio < 2.0:
                            detected_objects.append((x, y, w, h))
        
        return detected_objects, combined_mask
    
    def detect_features_for_tracking(self, gray_frame):
        points = cv2.goodFeaturesToTrack(gray_frame, mask=None, **self.feature_params)
        return points
    
    def lucas_kanade_tracking(self, prev_gray, curr_gray, prev_points):
        if prev_points is None or len(prev_points) == 0:
            return None, None
        
        curr_points, status, error = cv2.calcOpticalFlowPyrLK(
            prev_gray, 
            curr_gray, 
            prev_points, 
            None, 
            **self.lk_params
        )
        
        if curr_points is None:
            return None, None
        
        good_new = curr_points[status == 1]
        good_old = prev_points[status == 1]
        
        return good_new, good_old
    
    def visualize_optical_flow(self, frame, good_new, good_old):
        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel()
            c, d = old.ravel()
            a, b, c, d = int(a), int(b), int(c), int(d)
            
            cv2.line(frame, (a, b), (c, d), self.colors[i % 100].tolist(), 2)
            cv2.circle(frame, (a, b), 5, self.colors[i % 100].tolist(), -1)
        
        return frame
    
    def mean_shift_clustering_color(self, frame, detected_objects):
        for (x, y, w, h) in detected_objects:
            roi = frame[y:y+h, x:x+w]
            
            if roi.size == 0:
                continue
            
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            mask = cv2.inRange(hsv_roi, np.array((0., 60., 32.)), 
                              np.array((180., 255., 255.)))
            roi_hist = cv2.calcHist([hsv_roi], [0], mask, [180], [0, 180])
            cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)
        
        return frame
    
    def draw_detections(self, frame, detected_objects):
        for i, (x, y, w, h) in enumerate(detected_objects):
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Object {i+1}", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    
    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # object detection
        detected_objects, fg_mask = self.detect_objects_bg_subtraction(frame)
        frame = self.draw_detections(frame, detected_objects)
        
        # feature tracking
        if self.frame_idx % self.detect_interval == 0 or self.prev_points is None:
            self.prev_points = self.detect_features_for_tracking(gray)
        
        if self.prev_gray is not None and self.prev_points is not None:
            curr_points, prev_points = self.lucas_kanade_tracking(
                self.prev_gray, gray, self.prev_points
            )
            
            if curr_points is not None and len(curr_points) > 0:
                frame = self.visualize_optical_flow(frame, curr_points, prev_points)
                self.prev_points = curr_points.reshape(-1, 1, 2)
        
        self.prev_gray = gray.copy()
        self.frame_idx += 1
        
        cv2.putText(frame, f"Objects Detected: {len(detected_objects)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Features Tracked: {len(self.prev_points) if self.prev_points is not None else 0}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame, fg_mask
    
    def run(self):
        print("=== Object Detection and Tracking System ===")
        print("Press 'q' to quit, 'r' to reset tracking")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("End of video")
                break
            
            frame = cv2.resize(frame, (640, 480))
            processed_frame, fg_mask = self.process_frame(frame)
            
            cv2.imshow('Object Detection + Tracking', processed_frame)
            cv2.imshow('Foreground Mask (Segmentation)', fg_mask)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.prev_points = None
                print("Tracking reset")
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = ObjectDetectorTracker(video_source='video.mp4')
    tracker.run()