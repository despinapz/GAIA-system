from utils import INDEX_TYPE

from abc import ABC, abstractmethod

class BaseIndex(ABC):
    def __init__(self, fileName, index_type: INDEX_TYPE):
        self.fileName = fileName
        self.index_type = index_type

    def getType(self):
        return self.index_type
    
    def getDatasetPath(self):
        return self.fileName
    
    # @abstractmethod
    # def generateContext(self, locEntities: str):
    #     pass