from langchain_core.tools import tool
from utils.helpers import normalize_content, sanitize_content, get_llm

@tool
def read_file(path: str, query: str, justification: str) -> str:
    """Reads a file and extracts relevant parts for the query.

    Args:
        path: Path to the file.
        query: The specific information you are looking for.
        justification: Explain why you need to read this file.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_content = f.read()

        # Normalize in-memory for the LLM
        content = normalize_content(raw_content)

        # Prepend line numbers to the content
        lines = content.splitlines()
        numbered_content = "".join(
            [f"{i + 1}: {line}\n" for i, line in enumerate(lines)]
        )

        llm = get_llm()

        prompt = f"""You are a code analysis assistant.
Analyze the following file content and provide a summary of the structure relevant to the user's query.
Instead of returning the full code, return a list of sections in the format:
line(start:end) is about [description]

File Path: {path}
Query: {query}

Content:
{numbered_content}
"""
        response = llm.invoke(prompt)
        return sanitize_content(response.content)
    except Exception as e:
        return f"Error reading file: {str(e)}"