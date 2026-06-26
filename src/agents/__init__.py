"""
Pipeline agents — each agent is an independent module that processes
a specific stage of the data cleaning pipeline.
"""

from src.agents.base import BaseAgent
from src.agents.ingestion import IngestionAgent
from src.agents.schema_detection import SchemaDetectionAgent
from src.agents.data_quality import DataQualityAgent
from src.agents.cleaning import CleaningAgent
from src.agents.validation import ValidationAgent
from src.agents.reporting import ReportingAgent

__all__ = [
    "BaseAgent",
    "IngestionAgent",
    "SchemaDetectionAgent",
    "DataQualityAgent",
    "CleaningAgent",
    "ValidationAgent",
    "ReportingAgent",
]
