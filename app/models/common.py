from enum import Enum
from typing import Optional
from pydantic import BaseModel

class Status(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"

class AreaSource(str, Enum):
    COMPUTED = "computed"
    HANDWRITTEN = "handwritten"
