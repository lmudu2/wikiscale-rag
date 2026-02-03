import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def evaluate_faithfulness(question, context, answer):
    # The "Judge" Prompt
    judge_prompt = f"""
    You are an impartial judge for an AI system.
    Your task is to evaluate the 'Faithfulness' of the AI's Answer.
    
    Rule: The Answer must be derived ONLY from the provided Context.
    If the Answer contains facts NOT present in the Context, it is a FAIL.
    If the Answer contradicts the Context, it is a FAIL.
    
    Data to Grade:
    - User Question: {question}
    - Retrieved Context: {context}
    - AI Answer: {answer}
    
    Output Format:
    Return ONLY a JSON object: {{"score": 0 or 1, "reason": "Short explanation"}}
    (1 = Pass, 0 = Fail)
    """

    completion = client.chat.completions.create(
        messages=[{"role": "user", "content": judge_prompt}],
        model="llama-3.3-70b-versatile",
        response_format={"type": "json_object"} # Force JSON output
    )
    
    return json.loads(completion.choices[0].message.content)
