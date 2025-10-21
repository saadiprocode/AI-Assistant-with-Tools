from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import datetime
import requests
import os

load_dotenv()


@tool
def calculator(a: float, b: float, operation: str = "add") -> str:
    """Useful for performing arithmetic operations: add, subtract, multiply, divide"""
    try:
        if operation == "add":
            result = a + b
        elif operation == "subtract":
            result = a - b
        elif operation == "multiply":
            result = a * b
        elif operation == "divide":
            if b == 0:
                return "Error: Division by zero is not allowed."
            result = a / b
        else:
            return f"Unknown operation '{operation}'. Please use add, subtract, multiply, or divide."
        return f"The result of {operation} between {a} and {b} is {result}"
    except Exception as e:
        return f"Error in calculator: {str(e)}"

@tool
def say_hello(name: str) -> str:
    """Useful for greeting a user by name"""
    return f"Hello {name}, I hope you are having a wonderful day!"

@tool
def tell_time() -> str:
    """Useful for telling the current date and time"""
    now = datetime.datetime.now()
    return f"The current date and time is {now.strftime('%Y-%m-%d %H:%M:%S')}"

@tool
def get_weather(city: str) -> str:
    """Useful for checking the weather of a city"""
    try:
        api_key = os.getenv("OPENWEATHER_API_KEY")  # Set your key in .env
        if not api_key:
            return "Weather API key not found. Please set OPENWEATHER_API_KEY in your .env."
        
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        response = requests.get(url)
        data = response.json()

        if data.get("cod") != 200:
            return f"Error fetching weather: {data.get('message', 'Unknown error')}"

        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"]
        return f"The weather in {city} is {desc} with a temperature of {temp}°C."
    except Exception as e:
        return f"Error fetching weather: {str(e)}"


def main():
    model = ChatOpenAI(temperature=0)  # deterministic responses
    
    tools = [calculator, say_hello, tell_time, get_weather]
    agent_executor = create_react_agent(model, tools)
    
    print("\n🤖 Welcome! I'm your AI Assistant.")
    print("Type 'quit' to exit.")
    print("I can: calculate, greet you, tell time, and check weather 🌦️")
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() == "quit":
            print("Goodbye 👋")
            break
        
        print("\nAssistant: ", end="")
        try:
            for chunk in agent_executor.stream(
                {"messages": [HumanMessage(content=user_input)]}
            ):
                if "agent" in chunk and "messages" in chunk["agent"]:
                    for message in chunk["agent"]["messages"]:
                        print(message.content, end="")
            print()
        except Exception as e:
            print(f"\n[Error]: {str(e)}")


if __name__ == "__main__":
    main()
