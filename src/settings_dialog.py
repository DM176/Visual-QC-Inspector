"""
Settings Dialog for Visual QC Inspector
Provides advanced configuration options for the application.
"""

import json
import os
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
    QComboBox, QCheckBox, QPushButton, QGroupBox,
    QTabWidget, QTextEdit, QFileDialog, QMessageBox,
    QSlider, QProgressBar
)
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QFont

class SettingsDialog(QDialog):
    """Advanced settings dialog for the application."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced Settings")
        self.setModal(True)
        self.setMinimumSize(600, 500)
        
        # Initialize settings
        self.settings = QSettings("QC Inspector", "Visual QC Inspector")
        
        # Setup UI
        self.setup_ui()
        self.load_settings()
        
    def setup_ui(self):
        """Setup the settings dialog UI."""
        layout = QVBoxLayout(self)
        
        # Create tab widget
        tab_widget = QTabWidget()
        layout.addWidget(tab_widget)
        
        # Detection settings tab
        detection_tab = self.create_detection_tab()
        tab_widget.addTab(detection_tab, "Detection")
        
        # Camera settings tab
        camera_tab = self.create_camera_tab()
        tab_widget.addTab(camera_tab, "Camera")
        
        # Processing settings tab
        processing_tab = self.create_processing_tab()
        tab_widget.addTab(processing_tab, "Processing")
        
        # Report settings tab
        report_tab = self.create_report_tab()
        tab_widget.addTab(report_tab, "Reports")
        
        # Advanced settings tab
        advanced_tab = self.create_advanced_tab()
        tab_widget.addTab(advanced_tab, "Advanced")
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.reset_btn = QPushButton("Reset to Defaults")
        self.reset_btn.clicked.connect(self.reset_to_defaults)
        button_layout.addWidget(self.reset_btn)
        
        button_layout.addStretch()
        
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_btn)
        
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self.save_settings)
        button_layout.addWidget(self.save_btn)
        
        layout.addLayout(button_layout)
        
    def create_detection_tab(self):
        """Create the detection settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Model settings group
        model_group = QGroupBox("Model Settings")
        model_layout = QGridLayout(model_group)
        
        model_layout.addWidget(QLabel("Default Model:"), 0, 0)
        self.default_model_combo = QComboBox()
        self.default_model_combo.addItems(["YOLOv8n", "YOLOv8s", "YOLOv8m", "YOLOv8l", "YOLOv8x"])
        model_layout.addWidget(self.default_model_combo, 0, 1)
        
        model_layout.addWidget(QLabel("Confidence Threshold:"), 1, 0)
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.0, 1.0)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setValue(0.5)
        self.confidence_spin.setSuffix("")
        model_layout.addWidget(self.confidence_spin, 1, 1)
        
        model_layout.addWidget(QLabel("NMS Threshold:"), 2, 0)
        self.nms_spin = QDoubleSpinBox()
        self.nms_spin.setRange(0.0, 1.0)
        self.nms_spin.setSingleStep(0.05)
        self.nms_spin.setValue(0.45)
        self.nms_spin.setSuffix("")
        model_layout.addWidget(self.nms_spin, 2, 1)
        
        layout.addWidget(model_group)
        
        # Detection settings group
        detection_group = QGroupBox("Detection Settings")
        detection_layout = QGridLayout(detection_group)
        
        detection_layout.addWidget(QLabel("Max Detections:"), 0, 0)
        self.max_detections_spin = QSpinBox()
        self.max_detections_spin.setRange(1, 1000)
        self.max_detections_spin.setValue(100)
        detection_layout.addWidget(self.max_detections_spin, 0, 1)
        
        detection_layout.addWidget(QLabel("Input Size:"), 1, 0)
        self.input_size_combo = QComboBox()
        self.input_size_combo.addItems(["640", "832", "1024", "1280"])
        self.input_size_combo.setCurrentText("640")
        detection_layout.addWidget(self.input_size_combo, 1, 1)
        
        self.auto_preprocess_cb = QCheckBox("Auto Preprocessing")
        self.auto_preprocess_cb.setChecked(True)
        detection_layout.addWidget(self.auto_preprocess_cb, 2, 0, 1, 2)
        
        layout.addWidget(detection_group)
        
        layout.addStretch()
        return widget
        
    def create_camera_tab(self):
        """Create the camera settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Camera settings group
        camera_group = QGroupBox("Camera Configuration")
        camera_layout = QGridLayout(camera_group)
        
        camera_layout.addWidget(QLabel("Default Camera Index:"), 0, 0)
        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        self.camera_index_spin.setValue(0)
        camera_layout.addWidget(self.camera_index_spin, 0, 1)
        
        camera_layout.addWidget(QLabel("Frame Rate:"), 1, 0)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(30)
        self.fps_spin.setSuffix(" FPS")
        camera_layout.addWidget(self.fps_spin, 1, 1)
        
        camera_layout.addWidget(QLabel("Resolution:"), 2, 0)
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(["640x480", "1280x720", "1920x1080", "Custom"])
        camera_layout.addWidget(self.resolution_combo, 2, 1)
        
        camera_layout.addWidget(QLabel("Custom Width:"), 3, 0)
        self.custom_width_spin = QSpinBox()
        self.custom_width_spin.setRange(320, 3840)
        self.custom_width_spin.setValue(1280)
        self.custom_width_spin.setEnabled(False)
        camera_layout.addWidget(self.custom_width_spin, 3, 1)
        
        camera_layout.addWidget(QLabel("Custom Height:"), 4, 0)
        self.custom_height_spin = QSpinBox()
        self.custom_height_spin.setRange(240, 2160)
        self.custom_height_spin.setValue(720)
        self.custom_height_spin.setEnabled(False)
        camera_layout.addWidget(self.custom_height_spin, 4, 1)
        
        # Connect resolution combo to custom size controls
        self.resolution_combo.currentTextChanged.connect(self.on_resolution_changed)
        
        layout.addWidget(camera_group)
        
        # Real-time settings group
        realtime_group = QGroupBox("Real-time Processing")
        realtime_layout = QGridLayout(realtime_group)
        
        self.enable_realtime_cb = QCheckBox("Enable Real-time Processing")
        self.enable_realtime_cb.setChecked(True)
        realtime_layout.addWidget(self.enable_realtime_cb, 0, 0, 1, 2)
        
        realtime_layout.addWidget(QLabel("Processing Interval:"), 1, 0)
        self.processing_interval_spin = QSpinBox()
        self.processing_interval_spin.setRange(10, 1000)
        self.processing_interval_spin.setValue(100)
        self.processing_interval_spin.setSuffix(" ms")
        realtime_layout.addWidget(self.processing_interval_spin, 1, 1)
        
        self.skip_frames_cb = QCheckBox("Skip Frames for Performance")
        self.skip_frames_cb.setChecked(False)
        realtime_layout.addWidget(self.skip_frames_cb, 2, 0, 1, 2)
        
        layout.addWidget(realtime_group)
        
        layout.addStretch()
        return widget
        
    def create_processing_tab(self):
        """Create the processing settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Image preprocessing group
        preprocessing_group = QGroupBox("Image Preprocessing")
        preprocessing_layout = QGridLayout(preprocessing_group)
        
        self.enable_normalization_cb = QCheckBox("Enable Normalization")
        self.enable_normalization_cb.setChecked(True)
        preprocessing_layout.addWidget(self.enable_normalization_cb, 0, 0, 1, 2)
        
        self.enable_noise_reduction_cb = QCheckBox("Enable Noise Reduction")
        self.enable_noise_reduction_cb.setChecked(True)
        preprocessing_layout.addWidget(self.enable_noise_reduction_cb, 1, 0, 1, 2)
        
        preprocessing_layout.addWidget(QLabel("Gaussian Blur Kernel:"), 2, 0)
        self.blur_kernel_spin = QSpinBox()
        self.blur_kernel_spin.setRange(1, 15)
        self.blur_kernel_spin.setValue(5)
        self.blur_kernel_spin.setSuffix("")
        preprocessing_layout.addWidget(self.blur_kernel_spin, 2, 1)
        
        self.enable_contrast_enhancement_cb = QCheckBox("Enable Contrast Enhancement")
        self.enable_contrast_enhancement_cb.setChecked(False)
        preprocessing_layout.addWidget(self.enable_contrast_enhancement_cb, 3, 0, 1, 2)
        
        layout.addWidget(preprocessing_group)
        
        # Performance settings group
        performance_group = QGroupBox("Performance Settings")
        performance_layout = QGridLayout(performance_group)
        
        performance_layout.addWidget(QLabel("Max Image Size:"), 0, 0)
        self.max_image_size_spin = QSpinBox()
        self.max_image_size_spin.setRange(512, 2048)
        self.max_image_size_spin.setValue(1024)
        self.max_image_size_spin.setSuffix(" px")
        performance_layout.addWidget(self.max_image_size_spin, 0, 1)
        
        performance_layout.addWidget(QLabel("Thread Count:"), 1, 0)
        self.thread_count_spin = QSpinBox()
        self.thread_count_spin.setRange(1, 16)
        self.thread_count_spin.setValue(4)
        performance_layout.addWidget(self.thread_count_spin, 1, 1)
        
        self.enable_gpu_cb = QCheckBox("Enable GPU Acceleration")
        self.enable_gpu_cb.setChecked(True)
        performance_layout.addWidget(self.enable_gpu_cb, 2, 0, 1, 2)
        
        layout.addWidget(performance_group)
        
        layout.addStretch()
        return widget
        
    def create_report_tab(self):
        """Create the report settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Report settings group
        report_group = QGroupBox("Report Configuration")
        report_layout = QGridLayout(report_group)
        
        report_layout.addWidget(QLabel("Default Report Directory:"), 0, 0)
        self.report_dir_edit = QLineEdit()
        self.report_dir_edit.setText("reports")
        report_layout.addWidget(self.report_dir_edit, 0, 1)
        
        self.browse_report_dir_btn = QPushButton("Browse")
        self.browse_report_dir_btn.clicked.connect(self.browse_report_directory)
        report_layout.addWidget(self.browse_report_dir_btn, 0, 2)
        
        self.auto_generate_reports_cb = QCheckBox("Auto-generate Reports")
        self.auto_generate_reports_cb.setChecked(True)
        report_layout.addWidget(self.auto_generate_reports_cb, 1, 0, 1, 2)
        
        self.include_annotated_images_cb = QCheckBox("Include Annotated Images")
        self.include_annotated_images_cb.setChecked(True)
        report_layout.addWidget(self.include_annotated_images_cb, 2, 0, 1, 2)
        
        self.include_statistics_cb = QCheckBox("Include Statistics")
        self.include_statistics_cb.setChecked(True)
        report_layout.addWidget(self.include_statistics_cb, 3, 0, 1, 2)
        
        layout.addWidget(report_group)
        
        # Export settings group
        export_group = QGroupBox("Export Settings")
        export_layout = QGridLayout(export_group)
        
        self.auto_export_results_cb = QCheckBox("Auto-export Results")
        self.auto_export_results_cb.setChecked(False)
        export_layout.addWidget(self.auto_export_results_cb, 0, 0, 1, 2)
        
        export_layout.addWidget(QLabel("Default Export Format:"), 1, 0)
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems(["CSV", "JSON", "XML"])
        export_layout.addWidget(self.export_format_combo, 1, 1)
        
        layout.addWidget(export_group)
        
        layout.addStretch()
        return widget
        
    def create_advanced_tab(self):
        """Create the advanced settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Logging settings group
        logging_group = QGroupBox("Logging Configuration")
        logging_layout = QGridLayout(logging_group)
        
        self.enable_logging_cb = QCheckBox("Enable Logging")
        self.enable_logging_cb.setChecked(True)
        logging_layout.addWidget(self.enable_logging_cb, 0, 0, 1, 2)
        
        logging_layout.addWidget(QLabel("Log Level:"), 1, 0)
        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self.log_level_combo.setCurrentText("INFO")
        logging_layout.addWidget(self.log_level_combo, 1, 1)
        
        logging_layout.addWidget(QLabel("Log File:"), 2, 0)
        self.log_file_edit = QLineEdit()
        self.log_file_edit.setText("qc_inspector.log")
        logging_layout.addWidget(self.log_file_edit, 2, 1)
        
        layout.addWidget(logging_group)
        
        # Model management group
        model_mgmt_group = QGroupBox("Model Management")
        model_mgmt_layout = QGridLayout(model_mgmt_group)
        
        self.auto_download_models_cb = QCheckBox("Auto-download Models")
        self.auto_download_models_cb.setChecked(True)
        model_mgmt_layout.addWidget(self.auto_download_models_cb, 0, 0, 1, 2)
        
        model_mgmt_layout.addWidget(QLabel("Model Cache Directory:"), 1, 0)
        self.model_cache_edit = QLineEdit()
        self.model_cache_edit.setText("models")
        model_mgmt_layout.addWidget(self.model_cache_edit, 1, 1)
        
        layout.addWidget(model_mgmt_group)
        
        # Debug settings group
        debug_group = QGroupBox("Debug Settings")
        debug_layout = QGridLayout(debug_group)
        
        self.enable_debug_mode_cb = QCheckBox("Enable Debug Mode")
        self.enable_debug_mode_cb.setChecked(False)
        debug_layout.addWidget(self.enable_debug_mode_cb, 0, 0, 1, 2)
        
        self.show_detection_time_cb = QCheckBox("Show Detection Time")
        self.show_detection_time_cb.setChecked(True)
        debug_layout.addWidget(self.show_detection_time_cb, 1, 0, 1, 2)
        
        self.save_intermediate_results_cb = QCheckBox("Save Intermediate Results")
        self.save_intermediate_results_cb.setChecked(False)
        debug_layout.addWidget(self.save_intermediate_results_cb, 2, 0, 1, 2)
        
        layout.addWidget(debug_group)
        
        layout.addStretch()
        return widget
        
    def on_resolution_changed(self, resolution):
        """Handle resolution combo box change."""
        if resolution == "Custom":
            self.custom_width_spin.setEnabled(True)
            self.custom_height_spin.setEnabled(True)
        else:
            self.custom_width_spin.setEnabled(False)
            self.custom_height_spin.setEnabled(False)
            
    def browse_report_directory(self):
        """Browse for report directory."""
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select Report Directory",
            self.report_dir_edit.text()
        )
        if directory:
            self.report_dir_edit.setText(directory)
            
    def load_settings(self):
        """Load settings from QSettings."""
        # Detection settings
        self.default_model_combo.setCurrentText(
            self.settings.value("detection/default_model", "YOLOv8n")
        )
        self.confidence_spin.setValue(
            float(self.settings.value("detection/confidence", 0.5))
        )
        self.nms_spin.setValue(
            float(self.settings.value("detection/nms_threshold", 0.45))
        )
        self.max_detections_spin.setValue(
            int(self.settings.value("detection/max_detections", 100))
        )
        self.input_size_combo.setCurrentText(
            self.settings.value("detection/input_size", "640")
        )
        self.auto_preprocess_cb.setChecked(
            self.settings.value("detection/auto_preprocess", True, type=bool)
        )
        
        # Camera settings
        self.camera_index_spin.setValue(
            int(self.settings.value("camera/index", 0))
        )
        self.fps_spin.setValue(
            int(self.settings.value("camera/fps", 30))
        )
        self.resolution_combo.setCurrentText(
            self.settings.value("camera/resolution", "640x480")
        )
        self.custom_width_spin.setValue(
            int(self.settings.value("camera/custom_width", 1280))
        )
        self.custom_height_spin.setValue(
            int(self.settings.value("camera/custom_height", 720))
        )
        self.enable_realtime_cb.setChecked(
            self.settings.value("camera/enable_realtime", True, type=bool)
        )
        self.processing_interval_spin.setValue(
            int(self.settings.value("camera/processing_interval", 100))
        )
        self.skip_frames_cb.setChecked(
            self.settings.value("camera/skip_frames", False, type=bool)
        )
        
        # Processing settings
        self.enable_normalization_cb.setChecked(
            self.settings.value("processing/enable_normalization", True, type=bool)
        )
        self.enable_noise_reduction_cb.setChecked(
            self.settings.value("processing/enable_noise_reduction", True, type=bool)
        )
        self.blur_kernel_spin.setValue(
            int(self.settings.value("processing/blur_kernel", 5))
        )
        self.enable_contrast_enhancement_cb.setChecked(
            self.settings.value("processing/enable_contrast_enhancement", False, type=bool)
        )
        self.max_image_size_spin.setValue(
            int(self.settings.value("processing/max_image_size", 1024))
        )
        self.thread_count_spin.setValue(
            int(self.settings.value("processing/thread_count", 4))
        )
        self.enable_gpu_cb.setChecked(
            self.settings.value("processing/enable_gpu", True, type=bool)
        )
        
        # Report settings
        self.report_dir_edit.setText(
            self.settings.value("reports/directory", "reports")
        )
        self.auto_generate_reports_cb.setChecked(
            self.settings.value("reports/auto_generate", True, type=bool)
        )
        self.include_annotated_images_cb.setChecked(
            self.settings.value("reports/include_annotated_images", True, type=bool)
        )
        self.include_statistics_cb.setChecked(
            self.settings.value("reports/include_statistics", True, type=bool)
        )
        self.auto_export_results_cb.setChecked(
            self.settings.value("reports/auto_export", False, type=bool)
        )
        self.export_format_combo.setCurrentText(
            self.settings.value("reports/export_format", "CSV")
        )
        
        # Advanced settings
        self.enable_logging_cb.setChecked(
            self.settings.value("advanced/enable_logging", True, type=bool)
        )
        self.log_level_combo.setCurrentText(
            self.settings.value("advanced/log_level", "INFO")
        )
        self.log_file_edit.setText(
            self.settings.value("advanced/log_file", "qc_inspector.log")
        )
        self.auto_download_models_cb.setChecked(
            self.settings.value("advanced/auto_download_models", True, type=bool)
        )
        self.model_cache_edit.setText(
            self.settings.value("advanced/model_cache", "models")
        )
        self.enable_debug_mode_cb.setChecked(
            self.settings.value("advanced/debug_mode", False, type=bool)
        )
        self.show_detection_time_cb.setChecked(
            self.settings.value("advanced/show_detection_time", True, type=bool)
        )
        self.save_intermediate_results_cb.setChecked(
            self.settings.value("advanced/save_intermediate", False, type=bool)
        )
        
    def save_settings(self):
        """Save settings to QSettings."""
        # Detection settings
        self.settings.setValue("detection/default_model", self.default_model_combo.currentText())
        self.settings.setValue("detection/confidence", self.confidence_spin.value())
        self.settings.setValue("detection/nms_threshold", self.nms_spin.value())
        self.settings.setValue("detection/max_detections", self.max_detections_spin.value())
        self.settings.setValue("detection/input_size", self.input_size_combo.currentText())
        self.settings.setValue("detection/auto_preprocess", self.auto_preprocess_cb.isChecked())
        
        # Camera settings
        self.settings.setValue("camera/index", self.camera_index_spin.value())
        self.settings.setValue("camera/fps", self.fps_spin.value())
        self.settings.setValue("camera/resolution", self.resolution_combo.currentText())
        self.settings.setValue("camera/custom_width", self.custom_width_spin.value())
        self.settings.setValue("camera/custom_height", self.custom_height_spin.value())
        self.settings.setValue("camera/enable_realtime", self.enable_realtime_cb.isChecked())
        self.settings.setValue("camera/processing_interval", self.processing_interval_spin.value())
        self.settings.setValue("camera/skip_frames", self.skip_frames_cb.isChecked())
        
        # Processing settings
        self.settings.setValue("processing/enable_normalization", self.enable_normalization_cb.isChecked())
        self.settings.setValue("processing/enable_noise_reduction", self.enable_noise_reduction_cb.isChecked())
        self.settings.setValue("processing/blur_kernel", self.blur_kernel_spin.value())
        self.settings.setValue("processing/enable_contrast_enhancement", self.enable_contrast_enhancement_cb.isChecked())
        self.settings.setValue("processing/max_image_size", self.max_image_size_spin.value())
        self.settings.setValue("processing/thread_count", self.thread_count_spin.value())
        self.settings.setValue("processing/enable_gpu", self.enable_gpu_cb.isChecked())
        
        # Report settings
        self.settings.setValue("reports/directory", self.report_dir_edit.text())
        self.settings.setValue("reports/auto_generate", self.auto_generate_reports_cb.isChecked())
        self.settings.setValue("reports/include_annotated_images", self.include_annotated_images_cb.isChecked())
        self.settings.setValue("reports/include_statistics", self.include_statistics_cb.isChecked())
        self.settings.setValue("reports/auto_export", self.auto_export_results_cb.isChecked())
        self.settings.setValue("reports/export_format", self.export_format_combo.currentText())
        
        # Advanced settings
        self.settings.setValue("advanced/enable_logging", self.enable_logging_cb.isChecked())
        self.settings.setValue("advanced/log_level", self.log_level_combo.currentText())
        self.settings.setValue("advanced/log_file", self.log_file_edit.text())
        self.settings.setValue("advanced/auto_download_models", self.auto_download_models_cb.isChecked())
        self.settings.setValue("advanced/model_cache", self.model_cache_edit.text())
        self.settings.setValue("advanced/debug_mode", self.enable_debug_mode_cb.isChecked())
        self.settings.setValue("advanced/show_detection_time", self.show_detection_time_cb.isChecked())
        self.settings.setValue("advanced/save_intermediate", self.save_intermediate_results_cb.isChecked())
        
        # Sync settings
        self.settings.sync()
        
        QMessageBox.information(self, "Settings", "Settings saved successfully!")
        self.accept()
        
    def reset_to_defaults(self):
        """Reset all settings to default values."""
        reply = QMessageBox.question(
            self,
            "Reset Settings",
            "Are you sure you want to reset all settings to default values?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.settings.clear()
            self.load_settings()
            QMessageBox.information(self, "Settings", "Settings reset to defaults!") 