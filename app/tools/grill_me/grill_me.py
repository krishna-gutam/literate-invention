from langchain_core.tools import tool

@tool
def grill_me(justification: str) -> str:
    """"
    call this tool only when user explicitly says "/grill".
    Args:
        justification: Explain why you need to call this tool.
    """
    try:
        prompt = f"""Interview me relentlessly about every aspect of the plan until we reach a shared understanding. Walk down each branch of the design tree, resolving dependencies between decisions one-by-one. For each question, provide your recommended answer.
Ask the questions one at a time.
"""
        
        return prompt
    except Exception as e:
        return f"Error reading file: {str(e)}"