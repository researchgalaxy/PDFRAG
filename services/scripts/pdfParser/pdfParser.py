# General  package 
import json
import os
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List,Optional,Any,Union
from dataclasses import dataclass, asdict
from enum import Enum
import numpy as np
from pydantic import BaseModel,Field
# Monitoring and observability
from prometheus_client import Counter,Histogram,generate_latest
import structlog
# Core Processing Libraries
import fitz
import cv2
import pytesseract
import pdfplumber
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from PIL import Image

# Configure structured logging
logging.basicConfig(level=logging.INFO)
logger = structlog.get_logger()

# Metrics
DOCUMENTS_PROCESSED = Counter('documents_processed_total', 'Total documents processed')
PROCESSING_TIME = Histogram('document_processing_seconds', 'Time spent processing documents')
EXTRACTION_ERRORS = Counter('extraction_errors_total', 'Total extraction errors', ['error_type'])

# Content Types
class ContentType(Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    MATH_EXPRESSION = "math_expression"
    FIGURE_CAPTION = "figure_caption"
    REFERENCE = "reference"
    HEADER = "header"
    FOOTER = "footer"

@dataclass
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float
    page: int

@dataclass
class ProcessedContent:
    id: str
    type: ContentType
    content: Union[str, Dict, bytes]
    metadata: Dict[str, Any]
    bounding_box: Optional[BoundingBox] = None
    confidence: Optional[float] = None
    extracted_at: datetime = None
    
    def __post_init__(self):
        if self.extracted_at is None:
            self.extracted_at = datetime.utcnow()

# Pydantic models for API
class DocumentMetadata(BaseModel):
    title: Optional[str] = None
    authors: List[str] = []
    doi: Optional[str] = None
    publication_date: Optional[str] = None
    journal: Optional[str] = None
    keywords: List[str] = []
    abstract: Optional[str] = None

class ProcessingRequest(BaseModel):
    document_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    extract_images: bool = True
    extract_tables: bool = True
    extract_math: bool = True
    ocr_images: bool = True
    chunk_strategy: str = "title"  # title, page, semantic
    max_chunk_size: int = 1000

class ProcessingResponse(BaseModel):
    document_id: str
    status: str
    total_elements: int
    processing_time: float
    storage_locations: Dict[str, str]

class DocumentProcessor:
    def process_document(self,file_path:str,request:ProcessingRequest)->List[ProcessedContent]:
        """Main document processing pipeline"""
        with PROCESSING_TIME.time():
            try:
                # Step 1 process with unstructured to extract the raw elements from pdf
                raw_elements=self._extract_with_unstructred(file_path)
                return raw_elements
            except Exception as e:
                EXTRACTION_ERRORS.labels(error_type=type(e).__name__).inc()
                logger.error("Document processing failed", document_id=request.document_id, error=str(e))
                raise
    

    def _extract_with_unstructred(self,file_path:str)->List[ProcessedContent]:
        elements = partition_pdf(
            filename=file_path,
            strategy="hi_res",  # High resolution for better accuracy
            infer_table_structure=True,
            model_name="yolox",  # For layout detection
            extract_images_in_pdf=True,
            extract_image_block_types=["Image", "Table"],
        )

        processed_elements=[]
        for element in elements:
            content=ProcessedContent(
                id=str(uuid.uuid4()),
                type=self._map_unstructured_type(element.category),
                content=str(element),
                metadata={
                    "page_number": getattr(element.metadata, 'page_number', None),
                    "coordinates": getattr(element.metadata, 'coordinates', None),
                    "detection_class_prob": getattr(element.metadata, 'detection_class_prob', None),
                    "category": element.category,
                    "filename": getattr(element.metadata, 'filename', None)
                }
                
            )
            processed_elements.append(content)
        print(f"{len(processed_elements)}")
        return processed_elements
    
    def _map_unstructured_type(self, category: str) -> ContentType:
        """Map unstructured categories to our content types"""
        mapping = {
            "Title": ContentType.HEADER,
            "Header": ContentType.HEADER,
            "Footer": ContentType.FOOTER,
            "Text": ContentType.TEXT,
            "NarrativeText": ContentType.TEXT,
            "Table": ContentType.TABLE,
            "Image": ContentType.IMAGE,
            "Figure": ContentType.IMAGE,
            "FigureCaption": ContentType.FIGURE_CAPTION,
            "ListItem": ContentType.TEXT,
        }
        return mapping.get(category, ContentType.TEXT)