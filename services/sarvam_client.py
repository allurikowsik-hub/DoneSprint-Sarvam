
import os

from dotenv import load_dotenv
from sarvamai import SarvamAI

load_dotenv()

API_KEY = os.getenv("SARVAM_API_KEY")
MODEL = os.getenv(
    "SARVAM_MODEL",
    "sarvam-105b-conversations"
)

if not API_KEY:
    raise ValueError(
        "SARVAM_API_KEY is missing. Check your .env file."
    )

client = SarvamAI(
    api_subscription_key=API_KEY
)


def generate_response(messages: list) -> str:
    """
    Send messages to Sarvam and return its response.
    """

    response = client.chat.completions_v2(
        model=MODEL,
        messages=messages
    )

    return response.choices[0].message.content
