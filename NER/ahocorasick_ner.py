import pandas as pd
import ahocorasick

from core.base_ner import BaseNER
from utils import NER_TYPE

class AhocorasickNER(BaseNER):
    def __init__(self):
        self.ahoc = None
        super().__init__(NER_TYPE.AHOCORASICK)
        
    def buildAhoCorasickTrie(self, locFile):
        """Loads CSV file and builds the Aho-Corasick trie once."""
        try:
            df = pd.read_csv(locFile)
            locations = df['LocationName'].astype(str).tolist()

            self.ahoc = ahocorasick.Automaton()
            for loc in locations:
                
                word = loc
                if word:
                    self.ahoc.add_word(word, word)

            self.ahoc.make_automaton()
            return self.ahoc
        except Exception as e:
            return None
        
    def extractEntities(self, query):
        """NER function for finding the locations included in a query."""
        tempMatches = []
        matches = []

        for end_index, original_keyword in self.ahoc.iter(query):
            print(end_index, original_keyword)
            # Calculate the start index of the match
            start_index = end_index - len(original_keyword) + 1
            
            # Check before
            if start_index > 0 and query[start_index - 1].isalnum():
                continue
            # Check after
            if end_index < len(query) - 1 and query[end_index + 1].isalnum():
                continue
            
            tempMatches.append(original_keyword)

        print(tempMatches)
        for entity in tempMatches: 
            substring = False
            for x in tempMatches: #iterate the list from the beginning
                
                if entity in x and not entity == x:
                    substring = True
            if substring == False:
                matches.append(entity)
        
        print(matches)

        
        if matches:
            print(matches)

            for loc in matches:
                print(f"- **{loc}**")

        return matches


        