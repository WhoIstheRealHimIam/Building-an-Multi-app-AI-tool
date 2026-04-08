import config
from openai import OpenAI

GROQ_URL = "https://api.groq.com/openai/v1"

API_KEY = getattr(config, "GROQ_API_KEY", None)
MODELS = getattr(
    config,
    "GROQ_MODELS",
    ["llama-3.1-8b-instant", "mixtral-8x7b-32768"]
)

# create client once
client = OpenAI(base_url=GROQ_URL, api_key=API_KEY) if API_KEY else None


def gen_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    if not API_KEY or not client:
        return "No API key found. Check your config."

    last_error = None

    for model in MODELS:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )

            if response.choices and response.choices[0].message:
                return response.choices[0].message.content

        except Exception as e:
            last_error = e
            print(f"[WARN] Model '{model}' failed: {e}")

    return (
        "All Groq models failed.\n"
        f"Tried: {MODELS}\n\n"
        "Possible fixes:\n"
        "1. Check your API key\n"
        "2. Try different models\n"
        "3. Check your internet connection\n\n"
        f"Last error: {type(last_error).__name__}: {last_error}"
    )

