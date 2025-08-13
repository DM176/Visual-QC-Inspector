"""
Camera Widget for Visual QC Inspector
Handles webcam capture and display functionality.
"""

import cv2
import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QHBoxLayout
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPixmap, QImage

class CameraWidget(QWidget):
    """Widget for camera capture and display."""
    
    frame_ready = Signal(np.ndarray)
    
    def __init__(self):
        super().__init__()
        self.camera = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.current_frame = None
        
        self.setup_ui()
        
    def setup_ui(self):
        """Setup the camera widget UI."""
        layout = QVBoxLayout(self)
        
        # Camera display
        self.camera_label = QLabel("Camera not active")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(320, 240)
        self.camera_label.setStyleSheet("""
            QLabel {
                border: 2px solid #cccccc;
                background-color: #f0f0f0;
                color: #666666;
            }
        """)
        layout.addWidget(self.camera_label)
        
        # Camera controls
        controls_layout = QHBoxLayout()
        
        self.capture_btn = QPushButton("Capture Frame")
        self.capture_btn.clicked.connect(self.capture_frame)
        self.capture_btn.setEnabled(False)
        controls_layout.addWidget(self.capture_btn)
        
        self.snapshot_btn = QPushButton("Take Snapshot")
        self.snapshot_btn.clicked.connect(self.take_snapshot)
        self.snapshot_btn.setEnabled(False)
        controls_layout.addWidget(self.snapshot_btn)
        
        layout.addLayout(controls_layout)
        
    def start_camera(self, camera_index=0):
        """Start the camera capture."""
        try:
            self.camera = cv2.VideoCapture(camera_index)
            if self.camera.isOpened():
                self.timer.start(30)  # 30ms = ~33 FPS
                self.capture_btn.setEnabled(True)
                self.snapshot_btn.setEnabled(True)
                self.camera_label.setText("Camera active")
                return True
            else:
                self.camera_label.setText("Failed to open camera")
                return False
        except Exception as e:
            self.camera_label.setText(f"Camera error: {str(e)}")
            return False
            
    def stop_camera(self):
        """Stop the camera capture."""
        self.timer.stop()
        if self.camera:
            self.camera.release()
            self.camera = None
            
        self.capture_btn.setEnabled(False)
        self.snapshot_btn.setEnabled(False)
        self.camera_label.setText("Camera not active")
        self.current_frame = None
        
    def update_frame(self):
        """Update the camera frame."""
        if self.camera and self.camera.isOpened():
            ret, frame = self.camera.read()
            if ret:
                self.current_frame = frame
                self.display_frame(frame)
                self.frame_ready.emit(frame)
                
    def display_frame(self, frame):
        """Display a frame in the camera label."""
        if frame is None:
            return
            
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to QImage
        height, width, channel = rgb_frame.shape
        bytes_per_line = 3 * width
        q_image = QImage(rgb_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.camera_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.camera_label.setPixmap(scaled_pixmap)
        
    def capture_frame(self):
        """Capture the current frame for processing."""
        if self.current_frame is not None:
            self.frame_ready.emit(self.current_frame)
            
    def take_snapshot(self):
        """Take a snapshot and save it."""
        if self.current_frame is not None:
            # Save the current frame
            filename = f"snapshot_{cv2.getTickCount()}.jpg"
            cv2.imwrite(filename, self.current_frame)
            
    def get_current_frame(self):
        """Get the current camera frame."""
        return self.current_frame
        
    def is_camera_active(self):
        """Check if camera is active."""
        return self.camera is not None and self.camera.isOpened()
        
    def closeEvent(self, event):
        """Handle widget close event."""
        self.stop_camera()
        super().closeEvent(event) 