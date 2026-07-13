import os
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents.react.agent import create_react_agent
from langchain.agents import AgentExecutor
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import time, traceback, json

load_dotenv()

@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression like '2 + 2' or '10 * 5'. Returns the result."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {e}"

@tool
def respond(text: str) -> str:
    """Generate a response to a question or statement. Use this for general chat."""
    return f"I received your message: '{text}'. For more detailed assistance, please ask me to calculate or perform a specific task."

def main():
    model_name = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    model = ChatOpenAI(model_name=model_name, temperature=0)
    tools = [calculate, respond]

    # Simple ReAct prompt that create_react_agent expects
    template = """You are an agent. You have access to the following tools:
{tools}

Use the format:
Question: {input}
Thought: think about what to do
Action: one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (repeat Thought/Action/Action Input/Observation as needed)
Final Answer: the final answer to the original question

Begin!

Question: {input}
{agent_scratchpad}
"""

    prompt = PromptTemplate(template=template, input_variables=["input", "tools", "tool_names", "agent_scratchpad"])

    agent = create_react_agent(llm=model, tools=tools, prompt=prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, handle_parsing_errors=True)

    print("Welcome to the Resume Critique Agent! Type 'exit' to quit.")
    print("You can ask me to perform calculations, generate QR codes, play games, and more.")

    while True:
        user_input = input("\nYou: ").strip()

        if user_input == 'exit':
            print("Goodbye!")
            break

        try:
            for attempt in range(3):
                result = agent_executor.invoke({"input": user_input})
                print("\nAssistant:")
                print(result)
                break
            else:
                print("Server error persists. Consider retrying later or using a local stub for testing.")
        except Exception as e:
            print(f"Attempt {attempt+1} error:", e)
            # show response / raw output if present
            resp = getattr(e, "response", None) or getattr(e, "llm_output", None) or getattr(e, "raw_output", None)
            try:
                print("Error response:", json.dumps(resp, default=str, indent=2))
            except Exception:
                print("Raw error response:", resp)
            traceback.print_exc()
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
            else:
                print("Server error persists. Consider retrying later or using a local stub for testing.")


if __name__ == "__main__":
    main()
