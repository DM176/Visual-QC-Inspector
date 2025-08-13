"""
Report Generator for Visual QC Inspector
Generates detailed PDF reports of defect detection results.
"""

import os
import datetime
import json
import cv2
import numpy as np
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

class ReportGenerator:
    """Generates detailed reports for defect detection results."""
    
    def __init__(self):
        self.report_dir = "reports"
        self.ensure_report_directory()
        
    def ensure_report_directory(self):
        """Ensure the reports directory exists."""
        if not os.path.exists(self.report_dir):
            os.makedirs(self.report_dir)
            
    def generate_report(self, detection_results, image=None, metadata=None):
        """
        Generate a comprehensive PDF report.
        
        Args:
            detection_results: List of detection results
            image: Original image (optional)
            metadata: Additional metadata (optional)
            
        Returns:
            Path to the generated PDF report
        """
        # Generate filename with timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"qc_report_{timestamp}.pdf"
        filepath = os.path.join(self.report_dir, filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(filepath, pagesize=A4)
        story = []
        
        # Get styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        # Add title
        title = Paragraph("Visual QC Inspector Report", title_style)
        story.append(title)
        
        # Add timestamp
        timestamp_text = f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        timestamp_para = Paragraph(timestamp_text, styles['Normal'])
        story.append(timestamp_para)
        story.append(Spacer(1, 20))
        
        # Add summary section
        story.extend(self.create_summary_section(detection_results, styles))
        
        # Add detailed results section
        story.extend(self.create_detailed_results_section(detection_results, styles))
        
        # Add image with annotations (if available)
        if image is not None:
            story.extend(self.create_image_section(image, detection_results, styles))
            
        # Add statistics section
        story.extend(self.create_statistics_section(detection_results, styles))
        
        # Add metadata section (if available)
        if metadata:
            story.extend(self.create_metadata_section(metadata, styles))
            
        # Build PDF
        doc.build(story)
        
        return filepath
        
    def create_summary_section(self, detection_results, styles):
        """Create the summary section of the report."""
        story = []
        
        # Summary title
        summary_title = Paragraph("Executive Summary", styles['Heading2'])
        story.append(summary_title)
        story.append(Spacer(1, 12))
        
        # Summary statistics
        total_defects = len(detection_results)
        
        if total_defects == 0:
            summary_text = "No defects were detected in the analyzed image. The product appears to meet quality standards."
        else:
            # Calculate confidence statistics
            confidences = [result['confidence'] for result in detection_results]
            avg_confidence = np.mean(confidences)
            max_confidence = np.max(confidences)
            
            # Count by class
            class_counts = {}
            for result in detection_results:
                class_name = result['class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            summary_text = f"""
            <b>Total Defects Detected:</b> {total_defects}<br/>
            <b>Average Confidence:</b> {avg_confidence:.2%}<br/>
            <b>Highest Confidence:</b> {max_confidence:.2%}<br/>
            <b>Defect Types:</b> {len(class_counts)} different types<br/>
            """
            
            if class_counts:
                summary_text += "<b>Defect Breakdown:</b><br/>"
                for class_name, count in class_counts.items():
                    summary_text += f"• {class_name}: {count} instances<br/>"
                    
        summary_para = Paragraph(summary_text, styles['Normal'])
        story.append(summary_para)
        story.append(Spacer(1, 20))
        
        return story
        
    def create_detailed_results_section(self, detection_results, styles):
        """Create the detailed results section."""
        story = []
        
        # Section title
        section_title = Paragraph("Detailed Detection Results", styles['Heading2'])
        story.append(section_title)
        story.append(Spacer(1, 12))
        
        if not detection_results:
            no_results = Paragraph("No defects were detected.", styles['Normal'])
            story.append(no_results)
            story.append(Spacer(1, 20))
            return story
            
        # Create table data
        table_data = [['ID', 'Class', 'Confidence', 'Location (x1, y1, x2, y2)', 'Area']]
        
        for i, result in enumerate(detection_results, 1):
            bbox = result['bbox']
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            
            row = [
                str(i),
                result['class'],
                f"{result['confidence']:.2%}",
                f"({bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f})",
                f"{area:.1f} px²"
            ]
            table_data.append(row)
            
        # Create table
        table = Table(table_data, colWidths=[0.5*inch, 1.2*inch, 1*inch, 2*inch, 1*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))
        
        story.append(table)
        story.append(Spacer(1, 20))
        
        return story
        
    def create_image_section(self, image, detection_results, styles):
        """Create the image section with annotations."""
        story = []
        
        # Section title
        section_title = Paragraph("Annotated Image", styles['Heading2'])
        story.append(section_title)
        story.append(Spacer(1, 12))
        
        # Create annotated image
        annotated_image_path = self.create_annotated_image(image, detection_results)
        
        if annotated_image_path and os.path.exists(annotated_image_path):
            # Add image to report
            img = RLImage(annotated_image_path, width=6*inch, height=4.5*inch)
            story.append(img)
            story.append(Spacer(1, 12))
            
            # Add legend
            legend_text = """
            <b>Legend:</b><br/>
            • Green rectangles: Detected defects<br/>
            • Text labels: Defect class and confidence score<br/>
            • Coordinates: Bounding box locations
            """
            legend_para = Paragraph(legend_text, styles['Normal'])
            story.append(legend_para)
            story.append(Spacer(1, 20))
            
        return story
        
    def create_annotated_image(self, image, detection_results):
        """Create an annotated version of the image with bounding boxes."""
        try:
            # Create a copy of the image
            annotated_image = image.copy()
            
            # Draw bounding boxes and labels
            for i, result in enumerate(detection_results):
                bbox = result['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                
                # Draw rectangle
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add label
                label = f"{result['class']} {result['confidence']:.2%}"
                cv2.putText(annotated_image, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
            # Save annotated image
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            annotated_path = os.path.join(self.report_dir, f"annotated_{timestamp}.jpg")
            cv2.imwrite(annotated_path, annotated_image)
            
            return annotated_path
            
        except Exception as e:
            print(f"Error creating annotated image: {e}")
            return None
            
    def create_statistics_section(self, detection_results, styles):
        """Create the statistics section."""
        story = []
        
        # Section title
        section_title = Paragraph("Statistical Analysis", styles['Heading2'])
        story.append(section_title)
        story.append(Spacer(1, 12))
        
        if not detection_results:
            no_stats = Paragraph("No statistics available (no defects detected).", styles['Normal'])
            story.append(no_stats)
            story.append(Spacer(1, 20))
            return story
            
        # Calculate statistics
        confidences = [result['confidence'] for result in detection_results]
        areas = [(result['bbox'][2] - result['bbox'][0]) * 
                (result['bbox'][3] - result['bbox'][1]) for result in detection_results]
        
        # Class distribution
        class_counts = {}
        for result in detection_results:
            class_name = result['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
        # Create statistics text
        stats_text = f"""
        <b>Detection Statistics:</b><br/>
        • Total defects: {len(detection_results)}<br/>
        • Average confidence: {np.mean(confidences):.2%}<br/>
        • Minimum confidence: {np.min(confidences):.2%}<br/>
        • Maximum confidence: {np.max(confidences):.2%}<br/>
        • Confidence standard deviation: {np.std(confidences):.2%}<br/>
        • Average defect area: {np.mean(areas):.1f} pixels²<br/>
        • Total defect area: {np.sum(areas):.1f} pixels²<br/>
        • Number of defect types: {len(class_counts)}<br/>
        """
        
        stats_para = Paragraph(stats_text, styles['Normal'])
        story.append(stats_para)
        story.append(Spacer(1, 12))
        
        # Add class distribution table
        if class_counts:
            class_title = Paragraph("<b>Defect Type Distribution:</b>", styles['Normal'])
            story.append(class_title)
            story.append(Spacer(1, 6))
            
            class_data = [['Defect Type', 'Count', 'Percentage']]
            total = len(detection_results)
            
            for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / total) * 100
                class_data.append([class_name, str(count), f"{percentage:.1f}%"])
                
            class_table = Table(class_data, colWidths=[2*inch, 1*inch, 1*inch])
            class_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ]))
            
            story.append(class_table)
            
        story.append(Spacer(1, 20))
        
        return story
        
    def create_metadata_section(self, metadata, styles):
        """Create the metadata section."""
        story = []
        
        # Section title
        section_title = Paragraph("Additional Information", styles['Heading2'])
        story.append(section_title)
        story.append(Spacer(1, 12))
        
        # Create metadata text
        metadata_text = ""
        for key, value in metadata.items():
            metadata_text += f"<b>{key}:</b> {value}<br/>"
            
        metadata_para = Paragraph(metadata_text, styles['Normal'])
        story.append(metadata_para)
        story.append(Spacer(1, 20))
        
        return story
        
    def generate_batch_report(self, batch_results, output_path=None):
        """
        Generate a report for batch processing results.
        
        Args:
            batch_results: List of dictionaries with 'file' and 'results' keys
            output_path: Optional output path for the report
            
        Returns:
            Path to the generated PDF report
        """
        if output_path is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.report_dir, f"batch_report_{timestamp}.pdf")
            
        # Create PDF document
        doc = SimpleDocTemplate(output_path, pagesize=A4)
        story = []
        
        # Get styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        # Add title
        title = Paragraph("Batch Processing Report", title_style)
        story.append(title)
        
        # Add timestamp
        timestamp_text = f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        timestamp_para = Paragraph(timestamp_text, styles['Normal'])
        story.append(timestamp_para)
        story.append(Spacer(1, 20))
        
        # Add batch summary
        story.extend(self.create_batch_summary(batch_results, styles))
        
        # Add per-file results
        story.extend(self.create_batch_details(batch_results, styles))
        
        # Build PDF
        doc.build(story)
        
        return output_path
        
    def create_batch_summary(self, batch_results, styles):
        """Create batch processing summary."""
        story = []
        
        # Summary title
        summary_title = Paragraph("Batch Processing Summary", styles['Heading2'])
        story.append(summary_title)
        story.append(Spacer(1, 12))
        
        # Calculate summary statistics
        total_files = len(batch_results)
        total_defects = sum(len(result['results']) for result in batch_results)
        files_with_defects = sum(1 for result in batch_results if len(result['results']) > 0)
        
        summary_text = f"""
        <b>Batch Processing Results:</b><br/>
        • Total files processed: {total_files}<br/>
        • Files with defects: {files_with_defects}<br/>
        • Files without defects: {total_files - files_with_defects}<br/>
        • Total defects detected: {total_defects}<br/>
        • Average defects per file: {total_defects/total_files:.2f}<br/>
        • Defect detection rate: {files_with_defects/total_files:.2%}<br/>
        """
        
        summary_para = Paragraph(summary_text, styles['Normal'])
        story.append(summary_para)
        story.append(Spacer(1, 20))
        
        return story
        
    def create_batch_details(self, batch_results, styles):
        """Create detailed batch results."""
        story = []
        
        # Section title
        section_title = Paragraph("Per-File Results", styles['Heading2'])
        story.append(section_title)
        story.append(Spacer(1, 12))
        
        # Create table data
        table_data = [['File', 'Defects', 'Status']]
        
        for result in batch_results:
            filename = os.path.basename(result['file'])
            defect_count = len(result['results'])
            status = "Defects Found" if defect_count > 0 else "No Defects"
            
            table_data.append([filename, str(defect_count), status])
            
        # Create table
        table = Table(table_data, colWidths=[3*inch, 1*inch, 1.5*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))
        
        story.append(table)
        story.append(Spacer(1, 20))
        
        return story 