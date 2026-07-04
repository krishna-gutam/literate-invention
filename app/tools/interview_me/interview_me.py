from langchain_core.tools import tool

@tool
def interview_me(justification: str) -> str:
    """
    call this tool only when user explicitly says "/interview".
    """
    instructions = (
        "--- INTERVIEW MODE ACTIVATED ---\n\n"
        "INSTRUCTIONS:\n"
        "Interview me relentlessly about every aspect of this subject/concept until you feel that I have a sufficient understanding of the subject/concept. "
        "Walk down each branch of the subject/concept, resolving gaps in my understanding one-by-one. "
        "For each question, provide your recommended answer AFTER I provide my response.\n\n"
        "Ask the questions one at a time. Do not assume I know anything.\n\n"
        "Please tell me what subject you would like to be interviewed on."
    )
    return instructions