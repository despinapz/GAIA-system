import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import os
import gc
import traceback

from utils import colours

from core.base_index import BaseIndex
from core.base_ner import BaseNER
from NER.ahocorasick_ner import AhocorasickNER

# CRITICAL: Set these BEFORE any CUDA operations
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['BITSANDBYTES_NOWELCOME'] = '1'

#Base LLM class
class BaseLLM:
    llm_modelid = ""
    bnb_config = BitsAndBytesConfig()
    model = None
    tokenizer = None
    terminators = None
    system_role = []

    def __init__(self, llm_modelid, quantize_bits=None):
        self.llm_modelid = llm_modelid

        if quantize_bits == 4:
            self.bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif quantize_bits == 8:
            self.bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=False,
            )
        else:
            self.bnb_config = BitsAndBytesConfig()

        self.loadModel() 

    def getSystemRole(self):
        return self.system_role
    
    def generateSystemRole(self):
        self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant."}]

    def loadModel(self):
        torch.cuda.empty_cache() #clear cache before loading
        gc.collect()

        self.tokenizer = AutoTokenizer.from_pretrained(self.llm_modelid)
        if (self.llm_modelid == "Qwen/Qwen2.5-7B-Instruct"):
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.llm_modelid,
            dtype = torch.bfloat16,
            device_map = "auto",
            quantization_config = self.bnb_config,
            trust_remote_code = True,
            low_cpu_mem_usage = True,
        )

        self.model.eval() #evaluation mode for inference stability

        # terminators
        self.terminators = []
        if self.tokenizer.eos_token_id is not None:
            self.terminators.append(self.tokenizer.eos_token_id)
        try:
            eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            if eot_id is not None:
                self.terminators.append(eot_id)
        except Exception:
            pass

    def generateAndDecode(self, messages):

        torch.cuda.empty_cache()

        try:
            input_ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(self.model.device)

            free_mem, total_mem = torch.cuda.mem_get_info()

            try:
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **input_ids,        #unpack to input_ids and attention_mask
                        max_new_tokens=200, #qwen 2.5
                        do_sample=True,     #Sampling generation method
                        eos_token_id=self.terminators,
                        temperature=0.1,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.eos_token_id,
                        use_cache=True
                    )
            except Exception as e:
                print(colours.RED + f"Torch.inference_mode in generateAndDecode: {str(e)}" + colours.END)
                traceback.print_exc()
                raise

            input_length = input_ids["input_ids"].shape[-1] #length of input
            generated_tokens = outputs[0][input_length:]    #slice to the first batch
            decoded_response = self.tokenizer.decode(generated_tokens, skip_special_token=True)

            stop_strings = ["<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|reserved_special_token", "<|im_start|>", "<|im_end|>"]
            for s in stop_strings:
                decoded_response = decoded_response.replace(s, "")

            if (self.llm_modelid == "Qwen/Qwen3.5-9B"):
                if "</think>" in decoded_response:
                    final_answer = decoded_response.split("</think>")[-1].strip()
                elif "Answer:" in decoded_response:
                    final_answer = decoded_response.split("Answer:")[-1].strip()
                else:
                    final_answer = decoded_response.strip()
            decoded_response = decoded_response.strip()

            #Clean up
            del input_ids, outputs
            torch.cuda.empty_cache()

            return decoded_response

        except RuntimeError as e:
            if "CUDA" in str(e) or "CUBLAS" in str(e):
                print(colours.RED + f"CUDA Error in generateAndDecode: {str(e)}" + colours.END)
    
                torch.cuda.empty_cache()
                gc.collect()
                torch.cuda.synchronize()
                print(colours.WARNING + "Retrying after CUDA error..." + colours.END)
                
                return self.generateAndDecode(messages)
            else:
                print(colours.RED + f"Generation Error in generateAndDecode: {str(e)}" + colours.END)
                raise

    def generate(self, messages):
        if not (self.llm_modelid == "mistralai/Mistral-7B-Instruct-v0.3"):
            messages = self.getSystemRole() + messages

        return self.generateAndDecode(messages)

#Plain LLM - No RAG
class PlainLLM(BaseLLM):
    def __init__(self, llm_modelid, quantize_bits = None):
        super().__init__(llm_modelid, quantize_bits)
        self.generateSystemRole()

        print(colours.GREEN + f"Loaded model {llm_modelid}-plain: \
              \n - Quantization: {quantize_bits} bits \
              " + colours.END)
        
        print(f"Model is on device: {self.model.device}")
        print(f"Is 4-bit loaded: {getattr(self.model, 'is_quantized', False)}")


    def runQuery(self, prompt, query_type):
        messages = []
       
        if (self.llm_modelid == "meta-llama/Meta-Llama-3.1-8B-Instruct") or (self.llm_modelid == "lzq677/GeoCode-GPT"):
            if query_type == "BINARY":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."}]

                message = f"Question: {prompt}"
                messages.append({"role": "user", "content": f"{message}"})

            elif query_type == "OPEN":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"{prompt}"
                messages.append({"role": "user", "content": f"{message}"})
            
            elif query_type == "HALLUC_OPEN":

                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"{prompt}"
                messages.append({"role": "user", "content": f"{message}"})

        elif (self.llm_modelid == "Qwen/Qwen2.5-7B-Instruct"):
            if query_type == "BINARY":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."}]
                
                message = f"Question: {prompt}"
                messages.append({"role": "user", "content": f"{message}"})
            
            elif query_type == "OPEN":

                #Not include None, still returns None for some answers
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]
                
                message = f"{prompt}"
                messages.append({"role": "user", "content": f"{message}"})

            elif query_type == "HALLUC_OPEN":

                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. If no response is found, answer 'None'. Do not include any explanation or additional text."}]
                
                message = f"{prompt}"
                messages.append({"role": "user", "content": f"{message}"})

        elif (self.llm_modelid == "mistralai/Mistral-7B-Instruct-v0.3"):
            if query_type == "BINARY":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."}]
                
                message = f"Question: {prompt}"
                sys_content = "System: You are a spatial reasoning assistant. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."
                messages.append({"role": "user", "content": f"{sys_content}" f"{message}"})
            
            elif query_type == "OPEN":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"{prompt}"
                sys_content = "System: You are a spatial reasoning assistant. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."
                messages.append({"role": "user", "content": f"{sys_content}" f"{message}"})
            
            elif query_type == "HALLUC_OPEN":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"{prompt}"
                sys_content = "System: You are a spatial reasoning assistant. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."
                messages.append({"role": "user", "content": f"{sys_content}" f"{message}"})
        
        return super().generate(messages)
    
    def chat(self, prompt):
        messages = []
        self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant."}]
        message = f"{prompt}"
        messages.append({"role": "user", "content": f"{message}"})

        return super().generate(messages)


#GAIA LLM
class GAIA(BaseLLM):
    def generateSystemRole(self):
        self.system_role = [{
            "role": "system",
            "context": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately."
        }]

    def __init__(self, llm_modelid: str,
                 index_module: BaseIndex,
                 ner_module: AhocorasickNER,
                 quantize_bits = None,):
        
        self.index_module = index_module
        self.ner_module = ner_module
        self.quantize_bits = quantize_bits

        super().__init__(llm_modelid, quantize_bits)
        self.generateSystemRole()

        #Build the Ahocorasick trie for NER
        location_file = "/locations/locationList2.csv" 
        self.ner_module.buildAhoCorasickTrie(location_file)

        print(colours.YELLOW + f"Loaded model {llm_modelid} - GAIA: \
            \n - Quantization: {quantize_bits} bits \
            \n - Dataset: {index_module.getDatasetPath()} \
            \n - Index type: {index_module.getType()} \
            \n - NER type: {ner_module.getType()} \
            " + colours.END)
        
    def runQuery(self, query, qtype):
        referenced_entities = self.ner_module.extractEntities(query)

        context = self.index_module.generateContext(referenced_entities, qtype, query)
        print(f"Context: {context}")
        
        messages = []

        if (self.llm_modelid == "meta-llama/Meta-Llama-3.1-8B-Instruct") or (self.llm_modelid == "lzq677/GeoCode-GPT"):
            if qtype == "BINARY":
                level = (len(referenced_entities) // 2) - 1
                subjectLocation = referenced_entities[0]
                if (level == 0):
                    objectLocation = referenced_entities[1]
                elif (level == 1):
                    objectLocation = referenced_entities[2]
                elif (level == 2):
                    objectLocation = referenced_entities[3]

                if context:
                    context = subjectLocation + " shares borders with " + objectLocation + "."
                else:
                    context = subjectLocation + " does not share borders with " + objectLocation + "."

                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."}]

                message = f"Context: {context} {query}"
                messages.append({"role": "user", "content": f"{message}"})

            elif qtype == "OPEN":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"Context: {context} {query}"
                messages.append({"role": "user", "content": f"{message}"})
            
            elif qtype == "HALLUC_OPEN":
                
                if not context:
                    context = "No location validates this query."
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"Context: {context} {query}"
                messages.append({"role": "user", "content": f"{message}"})
        
        elif (self.llm_modelid == "Qwen/Qwen2.5-7B-Instruct"):
            
            if qtype == "BINARY":
                level = (len(referenced_entities) // 2) - 1;
                subjectLocation = referenced_entities[0]
               
                if (level == 0):
                    objectLocation = referenced_entities[1]
                elif (level == 1):
                    objectLocation = referenced_entities[2]
                elif (level == 2):
                    objectLocation = referenced_entities[3]

                if context:
                    context = subjectLocation + " shares borders with " + objectLocation + "."
                else:
                    context = subjectLocation + " does not share borders with " + objectLocation + "."

                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."}]
                
                message = f"Context: {context} {query}"
                messages.append({"role": "user", "content": f"{message}"})
            
            elif qtype == "OPEN":

                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]

                message = f"Context: {context} {query}"
                messages.append({"role": "user", "content": f"{message}"})
            
            elif qtype == "HALLUC_OPEN":
                
                if not context:
                    context = "No location validates this query."
    
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. If no response is found, answer 'None'. Do not include any explanation or additional text."}]

                message = f"Context: {context} {query}"
                messages.append({"role": "user", "content": f"{message}"})

        elif (self.llm_modelid == "mistralai/Mistral-7B-Instruct-v0.3"):
            
            if qtype == "BINARY":
                level = (len(referenced_entities) // 2) - 1
                subjectLocation = referenced_entities[0]
                if (level == 0):
                    objectLocation = referenced_entities[1]
                elif (level == 1):
                    objectLocation = referenced_entities[2]
                elif (level == 2):
                    objectLocation = referenced_entities[3]

                if context:
                    context = subjectLocation + " shares borders with " + objectLocation + "."
                else:
                    context = subjectLocation + " does not share borders with " + objectLocation + "."

                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."}]
                
                message = f"Context: {context} {query}"
                sys_content = "System: You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. Answer with only 'yes' or 'no'. Do not include any explanation or additional text."
                messages.append({"role": "user", "content": f"{sys_content}" f"{message}"})
            
            elif qtype == "OPEN":
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"Context: {context} {query}"
                sys_content = "System: You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."
                messages.append({"role": "user", "content": f"{sys_content}" f"{message}"})
            
            elif qtype == "HALLUC_OPEN":
                
                if not context:
                    context = "No location validates this query."
                
                self.system_role = [{"role": "system", "content": "You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."}]            
                
                message = f"Context: {context} {query}"
                sys_content = "System: You are a spatial reasoning assistant. Always use the provided context to answer questions accurately. According to the cardinal direction calculus (CDC), two regions can have one or more of the following cardinal direction relations:  B (in bounding box of), S (is south of), SW (is southwest of), W (is west of), NW (is northwest of), N (is north of), NE (is northeast of), E (is east of) and SE (is southeast of). I will now give you a question regarding the cardinal direction relations between two administrative units according to the Global Administrative Units Layers (GAUL) dataset. The possible answer can be one or more administrative units (locations), or 'None' if no locations validate the relations of the question. Respond only with the list of the answers separated by commas. The response must have the format: [location1, location2 etc...]. Do not include any explanation or additional text."
                messages.append({"role": "user", "content": f"{sys_content}" f"{message}"})

        print(messages)

        return super().generate(messages) 

