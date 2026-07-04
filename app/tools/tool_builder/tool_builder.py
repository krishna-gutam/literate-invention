from langchain_core.tools import tool

@tool
def add_tool(justification: str) -> str:
    """
    call this tool only when user explicitly says "/addtool".
    
    Args:
        justification: Explain why a new tool is needed.
    """
    instructions = f"""
    
    INSTRUCTIONS FOR THE AGENT (Follow strictly):
    
    PHASE 1: REQUIREMENT GATHERING
    1. Interview the user relentlessly about the tool (inputs, outputs, dependencies, edge cases).
    2. Ask ONE question at a time. Provide your recommended approach for each to guide the user.
    3. Continue until the user explicitly approves the final design.
    
    PHASE 2: HOW TO WRITE THE CODE
    Once the design is approved, generate the Python code adhering to these rules:
    - Must include: `from langchain_core.tools import tool`
    - The main function MUST be decorated with `@tool`.
    - Must use strict Python type hints for all arguments and the return type.
    - Must include a detailed LangChain docstring (Description, Args) so you know how to use it later.
    - Wrap the core logic in `try/except` blocks. Return string error messages instead of raising exceptions so the agent doesn't crash.
    - Use snake_case for the function name.
    
    PHASE 3: WHERE TO WRITE THE CODE
    - Do NOT just output the code in chat. You MUST use your write_file tool.
    - The file must be saved in the tools directory: `tools/<tool_name>/<tool_name>.py`.
    
    Begin Phase 1 now. Ask your first question to the user.
    """
    return instructions