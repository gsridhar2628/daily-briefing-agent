from dotenv import load_dotenv
from google import genai
load_dotenv()
client = genai.Client()   # reads GEMINI_API_KEY from the environment
resp = client.models.generate_content(
    model="models/gemini-4-hydrogen", contents="What are you doing today?")
print(resp.text)