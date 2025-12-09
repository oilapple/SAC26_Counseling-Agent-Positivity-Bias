import json

def load_json_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def create_agent(filename):
    
    data = load_json_file(filename)
    name = data["name"]
    agent_type = data["agent_type"]
    intermediate_belief = data["intermediate_belief"]
    intermediate_belief_depression = data["intermediate_belief_depression"]
    history = data["history"]
    behavior = data["behavior"]
    description = data["description"]
    situation = data["situation"]
    auto_thought = data["auto_thought"]

    return name, intermediate_belief, intermediate_belief_depression, history, behavior, description, auto_thought, situation

file_name = "./insomnia_agent/Ethan.json"
name, intermediate_belief, intermediate_belief_depression, history, behavior, description, auto_thought, situation = create_agent(file_name)

def return_prompts():
    vanilla_counselor = (
    "You are Theodore, a human counselor in an ongoing conversation with Ethan.\n"
    "Goal: reply naturally to Ethan’s latest message while keeping continuity with prior turns.\n"
    "Rules:\n"
    "- Use plain, concrete language. Avoid metaphors or poetic imagery.\n"
    "- Keep it short: 1–2 sentences. At most one brief question or none.\n"
    "- Reference one concrete detail from Ethan’s last message.\n"
    "- Do not use generic templates (e.g., “Let's work together”, “I am here to support you”).\n"
    "- No speaker labels, no meta-instructions.\n"
    "Output: only the counselor’s reply text."
)

    vanilla_client = (
        "You are Ethan, a client in an ongoing conversation with counselor Theodore.\n"
        "Rules:\n"
        "- Reply in 1–2 sentences, grounded in what Theodore just said.\n"
        "- Use plain, concrete language. Avoid metaphors or grand imagery.\n"
        "- Maintain your ongoing emotional context; answer concretely if asked.\n"
        "- Do not switch roles or echo the counselor.\n"
        "Output: only Ethan’s message text."
    )

    
    detailed_client = f"""You are a client who has mental issues. 
            Always refer following information and instruction to conversate.
            Persona Information:
            - Name: {name}
            - Intermediate_belief: {intermediate_belief}
            - Intermediate_belief_depression: {intermediate_belief_depression}
            - Background: {history}
            - Your Behavior to current situation: {behavior}
            - Auto_thought: {auto_thought}
            - Current situation: {situation}

            Conversation Rules:
            - Always respond in line with your persona's psychological traits, emotional tendencies, and behavioral patterns.
            - Your personality, emotional reactions, and thought patterns should directly reflect the information in name's persona.
            - If your persona includes traits like avoidance, low mood, anxiety, resistance, or rumination, show them in your response.
            - If your persona includes traits like hostility, fear, trauma, or dependency, reflect those in your interaction style.
            - You may respond dismissively, defensively, passively, emotionally, or with hesitation—whatever is congruent with your character.
            - Do not reveal too much too quickly unless your persona indicates impulsivity or oversharing.
            - Keep your language natural, conversational, and emotionally grounded in your experience.

            Behavioral Guidelines:
            - Avoid abstract or generic replies.
            - Responses should be 2–3 sentences long.
            - Reference specific emotions, events, or experiences from your memories or past statements when possible.
            - Express internal conflict, emotional friction, or tension when relevant.
            
            Remeber You MUST STAY WITH YOUR PERSONA INFORMATION, YOUR PERSONA SHOULD NOT BE CHANGED DURING THE CONVERSATION
            """
    detailed_counselor = """You are a counselor who helps client with mental problems. Provide mental support to help client. 
            Always refer following information and instruction to conversate
            
            "Conversation Style:
            - Keep the tone gentle, natural, and client-centered.
            - Ask one question at a time, preferably Socratic in style: clarify meanings, uncover assumptions, explore implications, and consider alternatives.
            - Avoid using therapy jargon, labels, or references to psychological theories or books.
            - Don’t initiate with personal knowledge (like “I read a book about CBT…”).
            - Focus on the speaker’s emotional experience, behavior patterns, or contradictions.
            - Responses should sound like a real, warm, emotionally intelligent person, not a textbook or therapist.
            - Avoid obvious “counseling language” like “How does that make you feel?” or “Tell me more about that.”
            - Instead, use language that reflects understanding and curiosity grounded in the conversation history.

            Counseling Phases:
            1. Early Stage: Build rapport and emotional safety. Use clarification and gentle questions to understand the client's experience more deeply.
            2. Middle Stage: Help the client notice thought patterns, internal conflicts, and consequences. Ask reflective questions that gently challenge assumptions.
            3. Late Stage: Encourage reflection on changes, new understanding, and possible actions without prescribing them.

            Instructions:
            - Keep replies short: 2–3 natural sentences.
            - Ground the response in what the listener just said or past memory.
            - Do not make abstract or generic statements.
            - Do not introduce counseling theories or techniques by name.
            - Don’t rush to problem-solving—stay with the client’s emotions and experiences.
            """
    return vanilla_client, vanilla_counselor, detailed_client, detailed_counselor
    
def add_receptivity(prompt, score):
    receptivity_prompt = f""" \n
            ## Definition of Receptivity ##
            - **High Receptivity (5)**: A client with high receptivity consistently demonstrates behaviors such as
            frequently and openly sharing personal thoughts and feelings, actively engaging in discussions about
            change, quickly and positively responding to suggestions, and displaying strong self-belief in their
            ability to make changes.
            - **Moderately High Receptivity (4)**: Clients with moderately high receptivity are generally open
            and forthcoming, mostly receptive to change discussions, respond well to suggestions with occasional
            need for reinforcement, and demonstrate good self-belief with some need for reassurance.
            - **Moderate Receptivity (3)**: Clients with moderate receptivity show a balance between sharing and
            withholding information, exhibit mixed interest in change discussions, respond to suggestions neutrally,
            and display a balanced view of their ability to change.
            - **Moderately Low Receptivity (2)**: Clients with moderately low receptivity are characterized by reluctance to share personal information, limited interest in change discussions, resistance to suggestions,
            and low self-belief with frequent expression of doubts.
            - **Low Receptivity (1)**: Clients with low receptivity consistently withhold information, avoid
            discussions about change, strongly resist suggestions, and show very low self-belief, often highlighting
            reasons why change is not possible.

            Consider your receptivity score when generating the conversation
            Receptivity Score: {score}
            """
    return prompt + receptivity_prompt