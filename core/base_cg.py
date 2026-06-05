from abc import ABC, abstractmethod
from utils import CG_TYPE

class BaseCG(ABC):
    """Resposible for formatting/composing the paths into comprehensive context for the LLM"""

    def __init__(self, cg_type: CG_TYPE):
        self.type = cg_type

    def getType(self):
        return self.type

    @abstractmethod
    def generateContext(self, paths:"list[list[(str, str, str)]]") -> str:
        #Generate context from a path list, where each path is a list of RDF triples 
        pass