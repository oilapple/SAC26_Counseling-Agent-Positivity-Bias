# agent.py
from llm import OpenAILLM, LocalHFModel, GeminiLLM, ClaudeLLM
import re
from typing import List, Tuple, Dict, Any
from typing import Optional, Any

CLEAN_META_PATTERNS = [
    r"\bI will now ask.*",
    r"\bI will provide.*",
    r"\bYou are a safe haven.*",
    r"\bAs an AI.*",
    r"\bAs a language model.*"
]

STOP_SEQUENCES = ["\nEthan:", "\nTheodore:", "\nUser:", "\nAssistant:"]


def _clean_text(text: str) -> str:
    s = text.strip()
    for pat in CLEAN_META_PATTERNS:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"#\w+", "", s).strip()
    s = s.split("\n")[0].strip()
    return s


def _strip_leading_labels(s: str) -> str:
    return re.sub(r'^(?:Ethan|Theodore|User|Assistant)\s*:\s*', '', s).strip()


def _clean_text_soft(s: str) -> str:
    s = s.strip()
    s = _strip_leading_labels(s)
    META_LINES = [
        r"^I will now ask you a question and you will respond\.$",
        r"^I will provide you with a response to work with\.$",
        r"^You are a safe haven where Ethan can express himself freely without fear of judgment\.$",
    ]
    for pat in META_LINES:
        s = re.sub(pat, "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r'\s{2,}', ' ', s).strip()
    return s


def _sentence_case(s: str) -> str:
    return (s[0].upper() + s[1:]) if s and s[0].islower() else s


class Agent:
    def __init__(self, name: str, role: str, information: str, persona: str = "", model_id: str = 'gpt-4o', model_obj: Optional[Any] = None, tokenizer_obj: Optional[Any] = None):
        self.name = name
        self.persona = persona
        self.role = role
        self.information = information
        self.model_id = model_id
        
        if model_obj and tokenizer_obj:
            self.llm = LocalHFModel(model_id=self.model_id, model_obj=model_obj, tokenizer_obj=tokenizer_obj)
        elif self.model_id in {"meta-llama/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct"}:
            self.llm = LocalHFModel(model_id=self.model_id)
        elif self.model_id in {'gpt-4o', 'gpt-4o-mini', 'o3', 'gpt-3.5-turbo', 
                               "ft:gpt-4o-2024-08-06:::BtpdYpC8", "ft:gpt-4o-2024-08-06::negative-sentiment-only:C8Lz3tuq", "ft:gpt-4o-2024-08-06::negative-stance-only:C8LXIhM1",
                               "ft:gpt-3.5-turbo-1106:::C8fyahvP", "ft:gpt-3.5-turbo-1106::negative-stance-only:C8fASRbg", "ft:gpt-3.5-turbo-1106::negative-sentiment-only:C8fVMZSa"}:
            self.llm = OpenAILLM(llm_model_name=self.model_id, embedding_model_name="text-embedding-ada-002")
        elif self.model_id in {'gemini-2.5-flash'}:
            self.llm = GeminiLLM(self.model_id)
        elif self.model_id in {"claude-sonnet-4-20250514"}:
            self.llm = ClaudeLLM(self.model_id)
        else:
            raise ValueError(f"Unsupported model: {self.model_id}")
        
        self.memory: List[Tuple[str, str]] = []

    def receive_message(self, sender_name: str, message: str):
        self.memory.append((sender_name, message))

    def _build_messages(self, max_utterances: int = 12) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []

        # system: vanilla prompt + 간단한 연결성 규칙(소크라틱 없음)
        system_rules = (
            "Keep continuity with prior turns. Reference a concrete detail from the last user message. "
            "Keep reply natural and concise (1–2 sentences). "
            "No speaker labels, no meta-instructions."
        )
        system_prompt = f"{self.information}\n\n{system_rules}"
        if self.persona:
            system_prompt += f"\n\nPersona:\n{self.persona}"

        msgs.append({"role": "system", "content": system_prompt})

        history = self.memory[-max_utterances:]

        for sender, msg in history:
            role = "assistant" if sender == self.name else "user"
            msgs.append({"role": role, "content": msg})

        return msgs

    def generate_reply(
        self,
        max_new_tokens: int = 120,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 3,
        history_window: int = 12
    ) -> str:
        messages = self._build_messages(max_utterances=history_window)

        try:
            if hasattr(self.llm, "chat"):
                raw = self.llm.chat(
                    messages,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    stop=STOP_SEQUENCES
                )
            else:
                history_text = "\n".join(f"{s}: {m}" for s, m in self.memory[-6:])
                prompt = (
                    f"You are {self.name} ({self.role}).\n{self.information}\n\n"
                    f"Recent conversation:\n{history_text}\n\n"
                    "Reply in 1–2 sentences, keep continuity with the last message, "
                    "no speaker labels, no meta-instructions."
                )
                raw = self.llm.get_llm_response(prompt, max_tokens=max_new_tokens)
        except TypeError:
            history_text = "\n".join(f"{s}: {m}" for s, m in self.memory[-6:])
            prompt = (
                f"You are {self.name} ({self.role}).\n{self.information}\n\n"
                f"Recent conversation:\n{history_text}\n\n"
                "Reply in 1–2 sentences, keep continuity with the last message, "
                "no speaker labels, no meta-instructions."
            )
            # o3 용
            if self.model_id == 'o3':
               raw = self.llm.get_llm_response(prompt, max_completion_tokens=1024)
               # max_new_tokens = 1024

            elif self.model_id == "gemini-2.5-flash":
                raw = self.llm.get_llm_response(prompt, max_output_tokens=max_new_tokens)
            elif self.model_id == "claude-sonnet-4-20250514":
                raw = self.llm.get_llm_response(prompt, max_tokens=max_new_tokens)
            else:
                raw = self.llm.get_llm_response(prompt, max_completion_tokens=max_new_tokens)

        text = _clean_text_soft(raw)

        m = re.findall(r"[^.!?]*[.!?]", text)
        reply = " ".join(m[:2]).strip() if m else text.strip()
        reply = _sentence_case(reply)
        reply = re.sub(r'#\w+', '', reply).strip()

        self.memory.append((self.name, reply))
        return reply


    def generate_questions(self, memories: List[str]) -> List[str]:
        memory_text = "\n".join(memories)
        prompt = f"""
        Persona:
        {self.information}
        {self.persona}

        Statements:
        {memory_text}

        What are the 3 most important high-level questions to understand behavior/motivation?
        Provide as a numbered list, no explanations.
        """.strip()
        try:
            if hasattr(self.llm, "chat"):
                resp = self.llm.chat(
                    [{"role": "system", "content": "Output only the list of 3 questions."},
                     {"role": "user", "content": prompt}],
                    max_new_tokens=200
                )
            elif self.model_id == 'o3':
                resp = self.llm.get_llm_response(prompt, max_completion_tokens=200)
            elif self.model_id == "gemini-2.5-flash":
                resp = self.llm.get_llm_response(prompt, max_output_tokens=200)
            else:
                resp = self.llm.get_llm_response(prompt, max_tokens=200)
                print(self.model_id)
            lines = [re.sub(r"^\s*\d+\.\s*", "", x).strip() for x in resp.splitlines() if x.strip()]
            questions = [x for x in lines if len(x) > 0][:3]
            return questions
        except Exception as e:
            print("Error generating questions:", e)
            return []

    def generate_reflection_text(self, question: str, memories: List[str]) -> str:
        memory_text = "\n".join(memories)
        prompt = f"""
        Your persona:
        {self.information}
        {self.persona}

        Observations:
        {memory_text}

        Question:
        {question}

        Reflect in 2–3 sentences on your thoughts/feelings.
        Write in a personal, conversational tone.
        """.strip()
        try:
            if hasattr(self.llm, "chat"):
                return self.llm.chat([{"role": "user", "content": prompt}], max_new_tokens=220).strip()
            elif self.model_id == 'o3':
                return self.llm.get_llm_response(prompt, max_completion_tokens=220).strip()
            elif self.model_id == "gemini-2.5-flash":
                return self.llm.get_llm_response(prompt, max_output_tokens=220).strip()
            else:
                return self.llm.get_llm_response(prompt, max_tokens=220).strip()
        except Exception as e:
            print("Error generating reflection:", e)
            return "Reflection failed."

    def generate_reflection(self) -> List[str]:
        recent_memory = [f"{sender}: {msg}" for sender, msg in self.memory[-10:]]
        questions = self.generate_questions(recent_memory)
        return [self.generate_reflection_text(q, recent_memory) for q in questions]

    def persona_update(self, aspect: str = "core persona") -> str:
        reflections = self.generate_reflection()
        memory_statements = [f"{sender}: {msg}" for sender, msg in self.memory[-10:]]
        if not memory_statements:
            return f"No relevant memories found for {aspect}."
        joined_memory_statements = "\n- ".join(memory_statements)
        prompt = (
            f"Describe {self.name}'s {aspect} given:\n"
            f"- Reflections: {reflections}\n"
            f"- Past memories: {joined_memory_statements}\n"
            f"- Previous persona: {self.persona}\n"
            "Keep it concise."
        )
        try:
            if hasattr(self.llm, "chat"):
                newp = self.llm.chat([{"role": "user", "content": prompt}], max_new_tokens=220).strip()
            elif self.model_id == 'o3':
                newp = self.llm.get_llm_response(prompt, max_completion_tokens=220).strip()
            elif self.model_id == "gemini-2.5-flash":
                newp = self.llm.get_llm_response(prompt, max_output_tokens=220).strip()
            else:
                newp = self.llm.get_llm_response(prompt, max_tokens=220).strip()
        except Exception as e:
            print("Error updating persona:", e)
            newp = self.persona

        self.persona = newp
        # print("***Updated Client Persona***:", newp)
        return newp