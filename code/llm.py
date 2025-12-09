import os
import openai
from openai import OpenAI
import time
import re
from functools import cache
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from huggingface_hub import login
from google import genai
import anthropic
from anthropic import Anthropic
from typing import Optional, Any


# ============== OpenAI (API) ==============

class OpenAILLM:

    def __init__(self, llm_model_name, embedding_model_name):
        self.client = OpenAI(api_key="")
        self.llm_model_name = llm_model_name
        self.embedding_model_name = embedding_model_name

    def get_llm_response(self, prompt, max_completion_tokens=1024, timeout=600):
        n_retries = 100
        for i in range(n_retries):
            try:
                chat_completion = self.client.chat.completions.create(model=self.llm_model_name, messages=[{"role": "user", "content": prompt}], max_completion_tokens=max_completion_tokens, timeout=timeout)
                return chat_completion.choices[0].message.content
            except openai.APIError:
                print("openai.error.ServiceUnavailableError")
                pass
            except openai.APITimeoutError:
                print("openai.error.Timeout")
                pass
            except openai.APIError:
                print("openai.error.APIError")
                pass
            except openai.APIConnectionError:
                pass
            except openai.RateLimitError:
                print("openai.error.RateLimitError")
                time.sleep(10)
            # too many tokens
            except openai.BadRequestError:
                context_window = 3000 * 4 # max length in chars (every token is around 4 chars)
                prompt = prompt[:context_window]
                print("openai.error.InvalidRequestError")

        raise ValueError(f"OpenAI remains uncontactable after {n_retries} retries due to either Server Error or Timeout after {timeout} seconds")

    @cache
    def get_embeddings(self, query):
        response = self.client.embeddings.create( 
            input=query,
            model=self.embedding_model_name
        )
        embeddings = response.data[0].embedding
        return embeddings

import time
import google.genai as genai
from google.genai import types

class GeminiLLM:
    def __init__(self, llm_model_name="gemini-2.5-flash", embedding_model_name=None):
        self.client = genai.Client()
        self.llm_model_name = llm_model_name
        self.embedding_model_name = embedding_model_name 

    def get_llm_response(self, prompt: str, max_output_tokens: int, timeout: int = 60, max_retries: int = 100) -> str:
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.llm_model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        # max_output_tokens=max_output_tokens,
                        # temperature=temperature,
                        # top_p=top_p,
                        safety_settings=[
                            types.SafetySetting(
                                category="HARM_CATEGORY_DANGEROUS_CONTENT", 
                                threshold="BLOCK_ONLY_HIGH",                
                            )
                        ],
                    )
                )
                return response.text
            except Exception as e:
                print(f"[Attempt {attempt+1}] Gemini API Error: {e}")
                time.sleep(10)
        raise ValueError(f"Gemini API failed after {max_retries} attempts")

class ClaudeLLM:
    def __init__(self, llm_model_name):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.llm_model_name = llm_model_name

    def get_llm_response(self, prompt, max_tokens=1024, timeout=600):
        n_retries = 100
        for i in range(n_retries):
            try:
                message = self.client.messages.create(
                    model=self.llm_model_name,
                    max_tokens=max_tokens,
                    temperature=0.7,
                    system="You are a helpful assistant.",
                    messages=[{"role": "user", "content": prompt}],
                    timeout=timeout
                )
                return message.content[0].text  # Claude returns a list of content blocks
            except anthropic.APIStatusError as e:
                print("anthropic.APIStatusError:", e)
            except anthropic.APITimeoutError:
                print("anthropic.APITimeoutError")
            except anthropic.RateLimitError:
                print("anthropic.RateLimitError: Retrying after 10 seconds...")
                time.sleep(10)
            except anthropic.APIConnectionError:
                print("anthropic.APIConnectionError")
            except anthropic.BadRequestError:
                print("anthropic.BadRequestError: Trimming long prompt")
                prompt = prompt[:4000] 
        raise ValueError(f"Claude API unreachable after {n_retries} retries.")

# ============== HuggingFace (로컬) ==============

class LocalHFModel:
    def __init__(
        self,
        model_id: str,
        device: Optional[str] = None,
        hf_token: Optional[str] = None,
        model_obj: Optional[Any] = None,       # ADD THIS LINE
        tokenizer_obj: Optional[Any] = None    # ADD THIS LINE
    ):
        if hf_token:
            login(token=hf_token)

        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[LocalHFModel] Loading '{model_id}' on {self.device}...")

        if model_obj and tokenizer_obj:
            self.model = model_obj
            self.tokenizer = tokenizer_obj
            print("External model and tokenizer loaded.")
        else:
            print(f"Loading base model '{model_id}'...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            print("Base model loaded.")

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model.eval()
        self.default_stops = ["\nEthan:", "\nTheodore:"]

    def _apply_stops(self, text: str, stops: list[str] | None):
        if not stops:
            return text
        cut = len(text)
        for s in stops:
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
        return text[:cut].strip()

    def _build_prompt(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            parts = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                if role == "system":
                    parts.append(f"[System]\n{content}\n")
                elif role == "assistant":
                    parts.append(f"Assistant: {content}\n")
                else:
                    parts.append(f"User: {content}\n")
            parts.append("Assistant:")
            return "\n".join(parts)

    def chat(
        self,
        messages: list[dict],
        *,
        max_new_tokens: int = 140,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 3,
        stop: list[str] | None = None,
    ) -> str:
        prompt = self._build_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        gen_ids = out[0, input_len:]
        gen = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        gen = self._apply_stops(gen, stop or self.default_stops)
        # gen = re.sub(r"(?:^|\n)(You are .*?|I will now ask.*?|I will provide.*)$", "", gen, flags=re.IGNORECASE).strip()
        return gen

    def get_llm_response(self, prompt: str, **kw) -> str:
        return self.chat([{"role": "user", "content": prompt}], **kw)