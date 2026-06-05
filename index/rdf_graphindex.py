from core.base_index import BaseIndex

from utils import INDEX_TYPE

from rdflib.util import guess_format
from rdflib import Graph, URIRef, Literal, XSD

from collections import deque

import re

class RDFGraphIndex(BaseIndex):
    def __init__(self, filePath):
        super().__init__(filePath, INDEX_TYPE.RDF_GRAPH) 

        self.graph = Graph()
        self.graph.parse(filePath, format=guess_format(filePath)) #parse an RDF source and add the resulting triples to the Graph

        # query = """
        # SELECT ?s ?p ?o
        # WHERE {
        #     ?s ?p ?o .
        # }
        # LIMIT 10
        # """

        # for row in self.graph.query(query):
        #     print(f"S: {row.s}, P: {row.p}, O: {row.o}")

    # In case more than two locations are included in the query -> future plans
    def find_start_end_pairs(self, referenced_entities):
        start_end_pairs = []

        print(f"In find start end: {referenced_entities}")

        return start_end_pairs
    
    def get_full_URI(self, node:str) -> str:

        gaiar = "http://gaiakg.di.uoa.gr/reference/"
        gaiao = "http://gaiakg.di.uoa.gr/ontology/"

        query = """
        SELECT ?s WHERE {?s ?p ?o .}
        """
        
        bindings = {
            'p': URIRef("http://gaiakg.di.uoa.gr/ontology/hasName"),
            'o': Literal(node, datatype=XSD.string)
        }

        results = self.graph.query(query, initBindings=bindings)

        return [row.s for row in results]
    
    def find_all_shortest_paths(self, start:str, end:str) -> deque:
        queue = deque([(start, [])]) #Queue: (current_node, [list of triples])

        shortest_distance = float('inf')
        all_shortest_paths = []
        visited = {start: 0}
        max_length = 1
        
        while queue:
            current, path = queue.popleft() 
            current_distance = len(path)

            if current_distance >= max_length: 
                return []

            #If the shortest path is already found, and this one is longer, stop
            if current_distance > shortest_distance:
                break
            
            #Check if we reached the target
            if current == end:
                if current_distance < shortest_distance:
                    shortest_distance = current_distance
                    all_shortest_paths = [path] #first shortest path
                elif current_distance == shortest_distance:
                    all_shortest_paths.append(path) #another path of the same length
            
            for s, p, o in self.graph.triples((current, None, None)):
                new_distance = current_distance + 1

                if o not in visited or visited[o] >= new_distance:
                    visited[o] = new_distance

                    new_path = list(path)
                    new_path.append((s, p, o))
                    queue.append((o, new_path))

        return all_shortest_paths

    # Get all the shortests paths between the pairs of entities in the list
    # For our case, each list includes 2 locations 
    def _get_paths(self, pairs) -> "list[(str, str)]":
        all_paths = []
        for start, end in pairs:
            path = self.find_all_shortest_paths(start, end)
            if path:
                all_paths.append(path)
            else:
                path = self.find_all_shortest_paths(end, start)
                if path:
                    all_paths.append(path)
        return all_paths
    
    def cleanTriple(self, uriEntity):
        return str(uriEntity).split('/')[-1]
    
    def get_last_digit_index(self, text):
        return max([i for i, char in enumerate(text) if char.isdigit()])
    
    def getPathInformation(self, paths: "list[list[(str,str,str)]]") -> list:

        pathList = []
        for path in paths:
            for triple in path:
                
                for (s, p, o) in triple:
                    clean_s = self.cleanTriple(s)
                    clean_s1 = clean_s[self.get_last_digit_index(clean_s) + 1:]
                    
                    clean_p = self.cleanTriple(p)
                    clean_p1 = "".join([" " + char if char.isupper() else char for char in clean_p])
                    clean_p1 = clean_p1.lower().strip()
                    
                    clean_o = self.cleanTriple(o)
                    clean_o1 = clean_o[self.get_last_digit_index(clean_o) + 1:]

                    pathList.append(f"{clean_s1} {clean_p1} {clean_o1}")

        return pathList
    
    def getTriplesInformation(self, triples):
        
        triplesList = []
        for triple in triples:
                
            for (s, p, o) in triple:
                clean_s = self.cleanTriple(s)
                clean_s1 = clean_s[self.get_last_digit_index(clean_s) + 1:]
                
                clean_p = self.cleanTriple(p)
                clean_p1 = "".join([" " + char if char.isupper() else char for char in clean_p])
                clean_p1 = clean_p1.lower().strip()
                
                clean_o = self.cleanTriple(o)
                clean_o1 = clean_o[self.get_last_digit_index(clean_o) + 1:]

                triplesList.append(f"{clean_s1} {clean_p1} {clean_o1}")

                print(f"Second: {clean_s1} {clean_p1} {clean_o1}") 

        return triplesList

    
    def executeSparql(self, object1, relation, upperObj):
        print(f"In execute sparql with object {object1} and relation: {relation}.")
        relation = URIRef(relation)
        paths = []
        newobj = None

        if upperObj: #in case of same name locations validate with the upper level to get the correct location
            upO = upperObj[0]
            urelation = "http://gaiakg.di.uoa.gr/ontology/hasUpperLevel"
            for sU, pU, oU in self.graph.triples((None, urelation, upO)):
                print (sU, pU, oU)
                newobj = sU
        if newobj:
            object1 = newobj

        for s, p, o in self.graph.triples((None, relation, object1)):
            print (s, p, o)
            paths.append((s, p, o))
        
        return paths
    
    def executeSparqlBinary(self, subject1, object1, upperSub, upperObj):
        print(f"In execute sparql binary with subject {subject1} and object: {object1}.")
        paths = []
        newobj = None; newsub = None

        if upperSub: #in case of same name locations validate with the upper level to get the correct location
            upS = upperSub[0]
            urelation = "http://gaiakg.di.uoa.gr/ontology/hasUpperLevel"
            for sU, pU, oU in self.graph.triples((None, urelation, upS)):
                print (sU, pU, oU)
                newsub = sU
        if newsub:
            subject1 = newsub
        
        if upperObj: #in case of same name locations validate with the upper level to get the correct location
            upO = upperObj[0]
            urelation = "http://gaiakg.di.uoa.gr/ontology/hasUpperLevel"
            for sU, pU, oU in self.graph.triples((None, urelation, upO)):
                print (sU, pU, oU)
                newobj = sU
        if newobj:
            object1 = newobj

        for s, p, o in self.graph.triples((subject1, None, object1)):
            print (s, p, o)
            if len(paths) > 0:
                break
            paths.append((s, p, o))
        
        return paths

    def generateContext(self, referenced_entities, qtype, query):
        """At the current version, each query includes
         -- BINARY questions: two locations (reference region and primary region)
         -- OPEN questions:   one location  (reference region)
        """
        if (qtype == "BINARY"):
            """Entities will be 2 (level 0), 4 (level 1) or 6 (level 2)"""
            level = (len(referenced_entities) / 2).__ceil__() - 1

            start_end_pairs = []
            sameNameS = None; sameNameO = None
            subjectLocation = referenced_entities[0]; upperfullS = None
            objectLocation = ""; upperfullO = None

            fullS = self.get_full_URI(subjectLocation) 

            if (len(fullS) > 1): #in case we have more than one results, more than one locations share the same name -> get URI from one administrative level above and verify the name of the lower level based on the upper level
                upperfullS = referenced_entities[1]
                self.get_full_URI(upperfullS)
                sameNameS = True

            if (level == 0):
                objectLocation = referenced_entities[1]
            elif (level == 1):
                objectLocation = referenced_entities[2]
            elif (level == 2):
                objectLocation = referenced_entities[3]

            fullO = self.get_full_URI(objectLocation) 

            if (len(fullO) > 1): #in case we have more than one results, more than one locations share the same name -> get URI from one administrative level above and verify the name of the lower level based on the upper level
                if (level == 1):
                    upperfullO = referenced_entities[3]
                elif (level == 2):
                    upperfullO = referenced_entities[4]
                self.get_full_URI(upperfullO)
                sameNameO = True

            triples = self.executeSparqlBinary(fullS[0], fullO[0], upperfullS, upperfullO) #[(s,p,o),(s,p,o),...]

            #Generate context from the paths
            pathContext = self.getTriplesInformation([triples]) 

        elif (qtype == "OPEN") or (qtype == "HALLUC_OPEN"):
            
            #I have the reference region and the relation and I am searching for the primary region(s) (if they exists).
            
            cardinalRels = [" east of", " in bounding box of", " north of", " northeast of", " north of", " northwest of", " south of",
                " southeast of", " southwest of", " west of"]
            objectLocation = referenced_entities[0] #reference region
            upperfullO = None

            relation = [rel for rel in cardinalRels if rel in query] #north of, Goal: isNorthOf
            relation = relation[0].title().replace(" ","")
            relation = "is"+relation

            fullO = self.get_full_URI(objectLocation) 
            if (len(fullO) > 1): #in case we have more than one results, more than one locations share the same name -> get URI from one administrative level above and verify the name of the lower level based on the upper level
                upperfullO = referenced_entities[1]
                self.get_full_URI(upperfullO)
            fullP = "http://gaiakg.di.uoa.gr/ontology/"+relation 

            triples = self.executeSparql(fullO[0], fullP, upperfullO) #[(s,p,o),(s,p,o),...]

            #Generate context from the paths
            pathContext = self.getTriplesInformation([triples]) 

        return pathContext