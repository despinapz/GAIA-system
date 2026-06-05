from abc import ABC, abstractmethod
from utils import NER_TYPE

class BaseNER(ABC):
    def __init__(self, nerType = NER_TYPE):
        self.type = nerType

    def getType(self):
        return self.type

    @abstractmethod
    def extractEntities(self, text:str) -> "list[str]":
        pass