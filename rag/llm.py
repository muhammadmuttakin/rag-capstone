import google.generativeai as genai
from config import MODEL_NAME, GEMINI_API_KEY

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(MODEL_NAME)


def ask_llm(prompt: str, system_prompt: str = None):
    """
    Format 100% valid untuk Gemini (hanya role: user & model).
    System prompt digabung dalam satu pesan user.
    
    Error handling yang lebih ringan - hanya untuk kasus critical.
    """
    
    full_prompt = ""

    if system_prompt:
        full_prompt += f"### SYSTEM INSTRUCTION ###\n{system_prompt}\n\n"

    full_prompt += prompt

    messages = [
        {
            "role": "user",
            "parts": [
                {"text": full_prompt}
            ]
        }
    ]

    try:
        response = model.generate_content(messages)
        return response.text
    
    except Exception as e:

        print(f"[LLM Error] {e}")
        raise  