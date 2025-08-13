"""
Main Window for Visual QC Inspector
Provides the primary user interface for the application.
"""

import os
import sys
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QMessageBox,
    QTabWidget, QGroupBox, QGridLayout, QTextEdit,
    QProgressBar, QSpinBox, QComboBox, QCheckBox,
    QSplitter, QFrame, QScrollArea
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QSize
from PySide6.QtGui import QPixmap, QImage, QFont, QIcon
import cv2
import numpy as np

from .camera_widget import CameraWidget
from .image_processor import ImageProcessor
from .defect_detector import DefectDetector
from .report_generator import ReportGenerator
from .settings_dialog import SettingsDialog

class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Visual QC Inspector")
        self.setGeometry(100, 100, 1400, 900)
        
        # Initialize components
        self.image_processor = ImageProcessor()
        self.defect_detector = DefectDetector()
        self.report_generator = ReportGenerator()
        
        # Current image and results
        self.current_image = None
        self.detection_results = []
        
        # Setup UI
        self.setup_ui()
        self.setup_menu()
        self.setup_status_bar()
        
        # Setup timer for real-time processing
        self.processing_timer = QTimer()
        self.processing_timer.timeout.connect(self.process_current_frame)
        
    def setup_ui(self):
        """Setup the main user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel - Camera and Image Display
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # Right panel - Controls and Results
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        # Set splitter proportions
        splitter.setSizes([800, 600])
        
    def create_left_panel(self):
        """Create the left panel with camera and image display."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Camera widget
        self.camera_widget = CameraWidget()
        layout.addWidget(self.camera_widget)
        
        # Image display area
        self.image_label = QLabel("No image loaded")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 2px dashed #cccccc;
                background-color: #f0f0f0;
                color: #666666;
            }
        """)
        layout.addWidget(self.image_label)
        
        return panel
        
    def create_right_panel(self):
        """Create the right panel with controls and results."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Create tab widget
        tab_widget = QTabWidget()
        layout.addWidget(tab_widget)
        
        # Controls tab
        controls_tab = self.create_controls_tab()
        tab_widget.addTab(controls_tab, "Controls")
        
        # Results tab
        results_tab = self.create_results_tab()
        tab_widget.addTab(results_tab, "Results")
        
        # Settings tab
        settings_tab = self.create_settings_tab()
        tab_widget.addTab(settings_tab, "Settings")
        
        return panel
        
    def create_controls_tab(self):
        """Create the controls tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Image input group
        input_group = QGroupBox("Image Input")
        input_layout = QGridLayout(input_group)
        
        self.load_image_btn = QPushButton("Load Image")
        self.load_image_btn.clicked.connect(self.load_image)
        input_layout.addWidget(self.load_image_btn, 0, 0)
        
        self.camera_btn = QPushButton("Start Camera")
        self.camera_btn.setCheckable(True)
        self.camera_btn.clicked.connect(self.toggle_camera)
        input_layout.addWidget(self.camera_btn, 0, 1)
        
        layout.addWidget(input_group)
        
        # Processing group
        processing_group = QGroupBox("Processing")
        processing_layout = QGridLayout(processing_group)
        
        self.detect_btn = QPushButton("Detect Defects")
        self.detect_btn.clicked.connect(self.detect_defects)
        self.detect_btn.setEnabled(False)
        processing_layout.addWidget(self.detect_btn, 0, 0)
        
        self.batch_btn = QPushButton("Batch Process")
        self.batch_btn.clicked.connect(self.batch_process)
        processing_layout.addWidget(self.batch_btn, 0, 1)
        
        # Real-time processing
        self.realtime_cb = QCheckBox("Real-time Processing")
        self.realtime_cb.toggled.connect(self.toggle_realtime_processing)
        processing_layout.addWidget(self.realtime_cb, 1, 0, 1, 2)
        
        layout.addWidget(processing_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Report group
        report_group = QGroupBox("Reports")
        report_layout = QGridLayout(report_group)
        
        self.generate_report_btn = QPushButton("Generate Report")
        self.generate_report_btn.clicked.connect(self.generate_report)
        self.generate_report_btn.setEnabled(False)
        report_layout.addWidget(self.generate_report_btn, 0, 0)
        
        self.export_btn = QPushButton("Export Results")
        self.export_btn.clicked.connect(self.export_results)
        self.export_btn.setEnabled(False)
        report_layout.addWidget(self.export_btn, 0, 1)
        
        layout.addWidget(report_group)
        
        layout.addStretch()
        return widget
        
    def create_results_tab(self):
        """Create the results tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Results display
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        layout.addWidget(self.results_text)
        
        return widget
        
    def create_settings_tab(self):
        """Create the settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Detection settings
        detection_group = QGroupBox("Detection Settings")
        detection_layout = QGridLayout(detection_group)
        
        detection_layout.addWidget(QLabel("Confidence Threshold:"), 0, 0)
        self.confidence_spin = QSpinBox()
        self.confidence_spin.setRange(1, 100)
        self.confidence_spin.setValue(50)
        self.confidence_spin.setSuffix("%")
        detection_layout.addWidget(self.confidence_spin, 0, 1)
        
        detection_layout.addWidget(QLabel("Model:"), 1, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["YOLOv8n", "YOLOv8s", "YOLOv8m"])
        detection_layout.addWidget(self.model_combo, 1, 1)
        
        layout.addWidget(detection_group)
        
        # Camera settings
        camera_group = QGroupBox("Camera Settings")
        camera_layout = QGridLayout(camera_group)
        
        camera_layout.addWidget(QLabel("Camera Index:"), 0, 0)
        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        self.camera_index_spin.setValue(0)
        camera_layout.addWidget(self.camera_index_spin, 0, 1)
        
        layout.addWidget(camera_group)
        
        # Settings buttons
        settings_btn = QPushButton("Advanced Settings")
        settings_btn.clicked.connect(self.show_settings_dialog)
        layout.addWidget(settings_btn)
        
        layout.addStretch()
        return widget
        
    def setup_menu(self):
        """Setup the application menu."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        load_action = file_menu.addAction("Load Image")
        load_action.triggered.connect(self.load_image)
        
        save_action = file_menu.addAction("Save Results")
        save_action.triggered.connect(self.export_results)
        
        file_menu.addSeparator()
        
        exit_action = file_menu.addAction("Exit")
        exit_action.triggered.connect(self.close)
        
        # Tools menu
        tools_menu = menubar.addMenu("Tools")
        
        settings_action = tools_menu.addAction("Settings")
        settings_action.triggered.connect(self.show_settings_dialog)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = help_menu.addAction("About")
        about_action.triggered.connect(self.show_about)
        
    def setup_status_bar(self):
        """Setup the status bar."""
        self.statusBar().showMessage("Ready")
        
    def load_image(self):
        """Load an image from file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        
        if file_path:
            try:
                # Load image using OpenCV
                image = cv2.imread(file_path)
                if image is not None:
                    self.current_image = image
                    self.display_image(image)
                    self.detect_btn.setEnabled(True)
                    self.statusBar().showMessage(f"Loaded: {os.path.basename(file_path)}")
                else:
                    QMessageBox.warning(self, "Error", "Could not load the image.")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error loading image: {str(e)}")
                
    def display_image(self, image):
        """Display an image in the image label."""
        if image is None:
            return
            
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to QImage
        height, width, channel = rgb_image.shape
        bytes_per_line = 3 * width
        q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
        
    def toggle_camera(self):
        """Toggle camera on/off."""
        if self.camera_btn.isChecked():
            self.camera_widget.start_camera(self.camera_index_spin.value())
            self.statusBar().showMessage("Camera started")
        else:
            self.camera_widget.stop_camera()
            self.statusBar().showMessage("Camera stopped")
            
    def detect_defects(self):
        """Detect defects in the current image."""
        if self.current_image is None:
            QMessageBox.warning(self, "Warning", "No image loaded.")
            return
            
        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            
            # Get detection settings
            confidence = self.confidence_spin.value() / 100.0
            model_name = self.model_combo.currentText()
            
            # Perform detection
            self.detection_results = self.defect_detector.detect(
                self.current_image,
                confidence=confidence,
                model_name=model_name
            )
            
            # Display results
            self.display_results()
            
            # Enable report generation
            self.generate_report_btn.setEnabled(True)
            self.export_btn.setEnabled(True)
            
            self.progress_bar.setValue(100)
            self.statusBar().showMessage(f"Detection complete: {len(self.detection_results)} defects found")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Detection failed: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            
    def display_results(self):
        """Display detection results."""
        if not self.detection_results:
            self.results_text.setText("No defects detected.")
            return
            
        # Create results text
        results_text = f"Detection Results:\n\n"
        results_text += f"Total defects found: {len(self.detection_results)}\n\n"
        
        for i, result in enumerate(self.detection_results, 1):
            results_text += f"Defect {i}:\n"
            results_text += f"  Class: {result['class']}\n"
            results_text += f"  Confidence: {result['confidence']:.2%}\n"
            results_text += f"  Location: ({result['bbox'][0]:.1f}, {result['bbox'][1]:.1f}, "
            results_text += f"{result['bbox'][2]:.1f}, {result['bbox'][3]:.1f})\n\n"
            
        self.results_text.setText(results_text)
        
        # Draw bounding boxes on image
        if self.current_image is not None:
            annotated_image = self.current_image.copy()
            for result in self.detection_results:
                bbox = result['bbox']
                cv2.rectangle(
                    annotated_image,
                    (int(bbox[0]), int(bbox[1])),
                    (int(bbox[2]), int(bbox[3])),
                    (0, 255, 0),
                    2
                )
                cv2.putText(
                    annotated_image,
                    f"{result['class']} {result['confidence']:.2%}",
                    (int(bbox[0]), int(bbox[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1
                )
            self.display_image(annotated_image)
            
    def batch_process(self):
        """Process multiple images in batch."""
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder with Images")
        if not folder_path:
            return
            
        # Get image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        image_files = []
        for file in os.listdir(folder_path):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(folder_path, file))
                
        if not image_files:
            QMessageBox.warning(self, "Warning", "No image files found in the selected folder.")
            return
            
        # Process images
        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(len(image_files))
        
        all_results = []
        for i, image_file in enumerate(image_files):
            try:
                image = cv2.imread(image_file)
                if image is not None:
                    results = self.defect_detector.detect(
                        image,
                        confidence=self.confidence_spin.value() / 100.0,
                        model_name=self.model_combo.currentText()
                    )
                    all_results.append({
                        'file': image_file,
                        'results': results
                    })
            except Exception as e:
                print(f"Error processing {image_file}: {e}")
                
            self.progress_bar.setValue(i + 1)
            
        self.progress_bar.setVisible(False)
        
        # Display batch results
        self.display_batch_results(all_results)
        
    def display_batch_results(self, all_results):
        """Display batch processing results."""
        total_defects = sum(len(result['results']) for result in all_results)
        processed_files = len(all_results)
        
        results_text = f"Batch Processing Results:\n\n"
        results_text += f"Files processed: {processed_files}\n"
        results_text += f"Total defects found: {total_defects}\n\n"
        
        for result in all_results:
            results_text += f"File: {os.path.basename(result['file'])}\n"
            results_text += f"Defects: {len(result['results'])}\n\n"
            
        self.results_text.setText(results_text)
        
    def generate_report(self):
        """Generate a detailed report."""
        if not self.detection_results:
            QMessageBox.warning(self, "Warning", "No detection results to report.")
            return
            
        try:
            report_path = self.report_generator.generate_report(
                self.detection_results,
                self.current_image
            )
            QMessageBox.information(self, "Success", f"Report generated: {report_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to generate report: {str(e)}")
            
    def export_results(self):
        """Export results to file."""
        if not self.detection_results:
            QMessageBox.warning(self, "Warning", "No results to export.")
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results",
            "",
            "CSV Files (*.csv);;JSON Files (*.json)"
        )
        
        if file_path:
            try:
                # Export based on file extension
                if file_path.endswith('.csv'):
                    self.export_to_csv(file_path)
                elif file_path.endswith('.json'):
                    self.export_to_json(file_path)
                    
                QMessageBox.information(self, "Success", f"Results exported to: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")
                
    def export_to_csv(self, file_path):
        """Export results to CSV format."""
        import csv
        
        with open(file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Defect_ID', 'Class', 'Confidence', 'X1', 'Y1', 'X2', 'Y2'])
            
            for i, result in enumerate(self.detection_results, 1):
                bbox = result['bbox']
                writer.writerow([
                    i,
                    result['class'],
                    f"{result['confidence']:.4f}",
                    bbox[0], bbox[1], bbox[2], bbox[3]
                ])
                
    def export_to_json(self, file_path):
        """Export results to JSON format."""
        import json
        
        export_data = {
            'total_defects': len(self.detection_results),
            'detection_time': None,  # Could be added
            'defects': self.detection_results
        }
        
        with open(file_path, 'w') as jsonfile:
            json.dump(export_data, jsonfile, indent=2)
            
    def toggle_realtime_processing(self, enabled):
        """Toggle real-time processing."""
        if enabled:
            self.processing_timer.start(100)  # Process every 100ms
        else:
            self.processing_timer.stop()
            
    def process_current_frame(self):
        """Process the current camera frame."""
        if self.camera_widget.is_camera_active():
            frame = self.camera_widget.get_current_frame()
            if frame is not None:
                self.current_image = frame
                self.detect_defects()
                
    def show_settings_dialog(self):
        """Show the settings dialog."""
        dialog = SettingsDialog(self)
        dialog.exec()
        
    def show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About Visual QC Inspector",
            "Visual QC Inspector v1.0\n\n"
            "An automated quality control application using computer vision.\n\n"
            "Features:\n"
            "• Real-time defect detection\n"
            "• Image upload and analysis\n"
            "• Batch processing\n"
            "• Automated reporting\n"
            "• Customizable detection models"
        ) 