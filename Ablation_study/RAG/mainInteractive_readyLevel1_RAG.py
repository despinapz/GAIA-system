#%% [1]
import os

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1' 
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from collections import Counter
from tqdm import tqdm
import torch
import re
import time
import gc

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

import pandas as pd
import argparse

from utils import colours

from IPython import get_ipython
ipython = get_ipython()

if ipython is not None:
    ipython.run_line_magic('load_ext', 'autoreload')
    ipython.run_line_magic('autoreload', '2')

torch.cuda.empty_cache()
gc.collect()

REPEAT_FACTOR = 3
regex = re.compile('[^a-zA-Z]')
llm = None

def retrieve_context(query, top_k=3):

    query_embedding = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)
    _, indices = indexF.search(query_embedding, top_k)

    return [sentences[i] for i in indices[0] if i != -1]

def safe_cuda_operation(func, *args, max_retries=2, **kwargs):
    """Wrapper for CUDA operations with automatic retry on error"""

    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except RuntimeError as e:
            if "CUDA" in str(e) or "CUBLAS" in str(e):
                print(colours.RED + f"CUDA error (attempt {attempt+1}/{max_retries}): {str(e)}" + colours.END)
                
                torch.cuda.empty_cache()
                gc.collect()
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                if attempt < max_retries - 1:
                    print(colours.WARNING + "Retrying after cleanup..." + colours.END)
                    time.sleep(1)  # Brief pause
                else:
                    print(colours.RED + "Max retries reached, skipping query" + colours.END)
                    raise
            else:
                raise

def getContrDetResponse(query):
    responses = []
    
    for i in range(REPEAT_FACTOR):
        try:
            q = query.strip()

            context_sentences = retrieve_context(q, top_k=3)
            context_block = "\n".join(f"- {s}" for s in context_sentences)

            messages = [
                {
                    "role": "system",
                    "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Answer with only 'yes' or 'no'. Do not include any explanation or additional text.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {q}",
                },
            ]

            # Format prompt using the model's built-in chat template
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

            # Generate response
            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs, max_new_tokens=150, do_sample=False
                )

            # Slice off the input prompt tokens so only the generated answer is decoded
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
            response = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
            
            response = response.replace("\n", " ").lower()
            response = response.replace(".", " ")
            response = response.replace("</s>", "")
            response = response.replace(" ", "")
            responses.append(response)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(colours.WARNING + f"Error encountered, skipping query: '{query}'... ({str(e)[:100]})" + colours.END)
            response = "no response"
            responses.append(response)
            break
    
    counts = Counter(responses)
    most_prominent_response = counts.most_common(1)[0][0]
    
    if most_prominent_response not in ['yes', 'no']:
        print(colours.WARNING + f"Invalid response: {most_prominent_response}" + colours.END)
        most_prominent_response = "no response"
    
    return most_prominent_response

def getOpenResponse(query):
    responses = []
    
    for i in range(REPEAT_FACTOR):
        try:
            q = query.strip()
            
            context_sentences = retrieve_context(q, top_k=5)
            context_block = "\n".join(f"- {s}" for s in context_sentences)

            messages = [
                {
                    "role": "system",
                    #LLAMA
                    #"content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text.",
                    #QWEN
                    "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {q}",
                },
            ]

            # Format prompt using the model's built-in chat template
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

            # Generate response
            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs, max_new_tokens=150, do_sample=False
                )

            # Slice off the input prompt tokens so only the generated answer is decoded
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
            response = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

            response = response.replace("\n", " ")
            response = response.replace(".", " ")
            response = response.replace("</s>", "")
            response = response.replace(" ", "")
            responses.append(response)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(colours.WARNING + f"Error encountered, skipping query: '{query}'... ({str(e)[:100]})" + colours.END)
            response = "no response"
            responses.append(response)
            break
    
    counts = Counter(responses)
    most_prominent_response = counts.most_common(1)[0][0]
    
    return most_prominent_response

def getHallucOpenResponse(query):
    responses = []
    
    for i in range(REPEAT_FACTOR):
        try:

            q = query.strip()
                        
            context_sentences = retrieve_context(q, top_k=3)
            context_block = "\n".join(f"- {s}" for s in context_sentences)

            messages = [
                {
                    "role": "system",
                    #LLAMA
                    #"content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text.",
                    #QWEN
                    "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. If no response is found, answer 'None'. Do not include any explanation or additional text.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {q}",
                },
            ]

            # Format prompt using the model's built-in chat template
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

            # Generate response
            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs, max_new_tokens=150, do_sample=False
                )

            # Slice off the input prompt tokens so only the generated answer is decoded
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
            response = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
            
            response = response.replace("\n", " ")
            response = response.replace(".", " ")
            response = response.replace("</s>", "")
            response = response.replace(" ", "")
            responses.append(response)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            print(colours.WARNING + f"Error encountered, skipping query: '{query}'... ({str(e)[:100]})" + colours.END)
            response = "no response"
            responses.append(response)
            break
    
    counts = Counter(responses)
    most_prominent_response = counts.most_common(1)[0][0]
    
    return most_prominent_response


rdf_file_path_level1 = "gaiaKG_level1.nt"

level1_sentences = "GAIAdataset_sentences_directExtraction_1.csv"

#NEW
queries_file_path_contrDet = "SBF/level0/bench_queries_contradictionDetection_1.csv"
queries_file_path_directex = "SBF/level0/bench_queries_directExtraction_1.csv"
queries_file_path_halluc = "SBF/level0/bench_queries_hallucinations_1.csv"

queries_results_path = "results/results.csv"

modelLlama3_1 = "meta-llama/Meta-Llama-3.1-8B-Instruct"
modelQwen3_5 = "Qwen/Qwen3.5-9B"
modelQwen2_5 = "Qwen/Qwen2.5-7B-Instruct"
modelGeoCodeGPT = "lzq677/GeoCode-GPT"
modelMistral0_3 = "mistralai/Mistral-7B-Instruct-v0.3"

parser = argparse.ArgumentParser(description="Execute an LLM with optional RAG functionality.")
parser.add_argument("-rdfFile", type=str, default=rdf_file_path_level1)
parser.add_argument("-query_dataset_path", type=str, default=queries_file_path_contrDet)
parser.add_argument("-query_results_path", type=str, default=queries_results_path)
#parser.add_argument("-model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct", help="LLM model to load")
parser.add_argument("-model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="LLM model to load")
parser.add_argument("-mode", type=str, default="PLAIN", help="[PLAIN, GAIA]")
parser.add_argument("-qtype", type=str, default="directex", help="Query type [contrDet,directex,halluc] in query file.")
parser.add_argument("-quantize", type=str, default=4, help="Bit to quantize the model to. Options: [4,8].")
parser.add_argument("-k", type=int, default=1, help="Number of tuples to retrieve for context generation.")
#args = parser.parse_args()
args, unkown = parser.parse_known_args()

llm_modelid = args.model 
rdf_input_file = args.rdfFile
llm = None
mode = args.mode
qtype = args.qtype
input_dataset = args.query_dataset_path

llmname = ""
if (llm_modelid == "meta-llama/Meta-Llama-3.1-8B-Instruct"):
    llmname = "llama3_1"
elif (llm_modelid == "Qwen/Qwen2.5-7B-Instruct"):
    llmname = "qwen2_5"
elif (llm_modelid == "lzq677/GeoCode-GPT"):
    llmname = "geocode"
elif (llm_modelid == "mistralai/Mistral-7B-Instruct-v0.3"):
    llmname = "mistral0_3"
queries_results_path = "results/" + llmname + "/results_level1_RAG" + llmname + "_" + qtype.replace("/","") + ".csv"

if qtype == "contrDet/no":
    input_dataset = queries_file_path_contrDet
elif qtype == "directex":
    input_dataset = queries_file_path_directex
elif qtype == "halluc":
    input_dataset = queries_file_path_halluc

#%%

#Load local embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

#Load sentences and questions
with open(level1_sentences, "r", encoding="utf-8") as f:
    sentences = [line.strip() for line in f if line.strip()]

#Embed sentences and build FAISS index
sentence_embeddings = embedder.encode(sentences, convert_to_numpy=True)
faiss.normalize_L2(sentence_embeddings)

indexF = faiss.IndexFlatIP(sentence_embeddings.shape[1])
indexF.add(sentence_embeddings)

tokenizer = AutoTokenizer.from_pretrained(llm_modelid)
model = AutoModelForCausalLM.from_pretrained(
    llm_modelid,
    torch_dtype="auto",
    device_map="auto",  # Automatically uses GPU if available, otherwise CPU
)

#Load queries
df = pd.read_csv(input_dataset)
output_path = queries_results_path

# Write header
col_num = len(df.columns)
with open(output_path, "w") as f:
    if col_num == 3:
        f.write("type,query,truth,response\n")
    elif col_num == 2:
        f.write("query,truth,response\n")
    else:
        print(colours.RED + f"Invalid number of columns in file: {col_num}" + colours.END)

start = time.time()
failed_queries = 0

for index, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating queries..."):
    if col_num == 3:
        qtype = row['type']
        query = row['query']
        truth = row['truth'] if 'truth' in df.columns else ""
    else:
        query = row['query']
        truth = row['truth'] if 'truth' in df.columns else ""
        qtype = args.qtype

    if qtype == "halluc":
        truth = "None"

    if index >= 0:
        # Periodic cleanup (every 5 queries)
        if index % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()
            
        # More aggressive cleanup every 20 queries
        if index % 20 == 0 and index > 0:
            print(colours.CYAN + f"\n[Checkpoint {index}] Performing memory cleanup..." + colours.END)
            torch.cuda.empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        print(colours.YELLOW + f"Query Type: {qtype}, Query: {query}" + colours.END)

        try:
            # Get response
            if qtype == "contrDet":
                response = getContrDetResponse(query)
            elif qtype == "directex":
                response = getOpenResponse(query)
            elif qtype == "halluc":
                response = getHallucOpenResponse(query)
            else:
                print(colours.WARNING + f"Unknown query type '{qtype}', ignoring..." + colours.END)
                response = "no response"
            
            if response == "no response":
                failed_queries += 1

        except Exception as e:
            print(colours.RED + f"Unexpected error processing query: {e}" + colours.END)
            response = "no response"
            failed_queries += 1

        if isinstance(response, list):
            response = "; ".join(response)

        print(colours.RED + "response: " + str(response) + colours.END)

        # Write result
        if col_num == 3:
            pd.DataFrame([{
                "type": qtype,
                "query": query,
                "truth": truth,
                "response": response
            }]).to_csv(output_path, mode='a', index=False, header=False)
        else:
            pd.DataFrame([{
                "query": query,
                "truth": truth,
                "response": response
            }]).to_csv(output_path, mode='a', index=False, header=False)

elapsed = time.time() - start
print(f"\n{'='*60}")
print(f"✅ Completed in {elapsed:.2f} seconds")
print(f"📊 Total queries: {len(df)}")
print(f"❌ Failed queries: {failed_queries} ({failed_queries/len(df)*100:.1f}%)")
print(f"{'='*60}")
# %%
