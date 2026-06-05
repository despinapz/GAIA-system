class colours:
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    DARKCYAN = '\033[36m'
    CYAN = '\033[96m'
    RED = '\033[91m'
    GREEN = '\033[92m'
    PURPLE = '\033[35m'
    MAGENTA = '\033[35m'
    WARNING = '\033[93m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'

class INDEX_TYPE:
    NONE = 0,
    RDF_GRAPH = 1,

class NER_TYPE:
    NONE = 0,
    AHOCORASICK = 1,
    SPACY = 2,

class CG_TYPE:
    NONE=0,
    RDF_COMPOSITION=1,