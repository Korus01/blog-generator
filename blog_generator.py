from openai import OpenAI
import os
import time

# Read API key from env var: OPENAI_API_KEY
# (export OPENAI_API_KEY="sk-..." before running)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_blog(paragraph_topic: str, *, model: str = "gpt-3.5-turbo",
                  temperature: float = 0.3, max_tokens: int = 400) -> str:
    """
    Generate a single blog paragraph about `paragraph_topic`.
    """
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that writes clear, well-structured blog paragraphs."},
            {"role": "user", "content": f"Write a concise paragraph about: {paragraph_topic}."}
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()

def safe_generate(topic: str, retries: int = 3, backoff_sec: int = 20) -> str:
    """
    Retry on transient errors (e.g., rate limits).
    """
    for attempt in range(1, retries + 1):
        try:
            return generate_blog(topic)
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(backoff_sec * attempt)

def main():
    print("📝 Blog Generator (ChatGPT). Type Y to add paragraphs, anything else to quit.\n")
    save = input("Save output to file? (Y/N): ").strip().upper() == "Y"
    outfile = None
    if save:
        default_name = "blog_output.txt"
        name = input(f"Filename [{default_name}]: ").strip() or default_name
        outfile = open(name, "a", encoding="utf-8")
        print(f"Saving to {name}\n")

    try:
        while True:
            answer = input("Write a paragraph? (Y/N): ").strip().upper()
            if answer != "Y":
                print("Goodbye! ✅")
                break
            topic = input("Topic for this paragraph: ").strip()
            print("\nGenerating…\n")
            paragraph = safe_generate(topic)
            print(paragraph, "\n", "-" * 60, "\n", sep="")
            if outfile:
                outfile.write(paragraph + "\n\n" + "-" * 60 + "\n\n")
    finally:
        if outfile:
            outfile.close()

if __name__ == "__main__":
    # Ensure key is present
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Missing OPENAI_API_KEY environment variable.")
    main()
