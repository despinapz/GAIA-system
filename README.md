# GAIA system 

This is the source code of the system **GAIA** and the **SBF benchmark** for the paper **"GAIA: Enhancing the Factual Geospatial Knowledge of Large Language Models using Graph Retrieval-Augmented Generation"** (*under review*).

## Requirements
* [Python RDFLib](https://rdflib.readthedocs.io/en/stable/)

## Contents
* `model.py`: The **GAIA** and **PLAIN** LLM classes. This file also includes the *prompts* used for the experimental evaluation of the paper.
* `SBF` folder: the **Spatial Benchmark For Factual Knowledge (SBF)**.
* `locations/locationList.csv`: the file which includes the names of all the administrative division units of the [GAUL dataset](https://www.fao.org/hih-geospatial-platform/news/detail/now-available--the-global-administrative-unit-layers-(gaul)-dataset---2024-edition/en). It is used for the NER component where we construct the trie for the Aho-Corashik algorithm.
* `resutls` folder: the confusion matrices for the contradiction detection task.

## Execution
```
python mainInteractive_readyLevel0.py 
```
- `-mode`: [PLAIN, GAIA]
- `-model`: the LLM to be executed   
- `-qtype`: [contrDet, directex, halluc] The three tasks of the **SBF benchmark**: 
    - Contradiction detection
    - Direct Extraction
    - Hallucination Detection
- `-rdfFile`: The knowledge graph **GAIA-KG**.    

## License
MIT all rights reserved.