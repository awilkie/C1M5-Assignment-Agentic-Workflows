import os
import google.generativeai as genai
from types import SimpleNamespace
from dotenv import load_dotenv

load_dotenv()

# Configure GenAI
api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

class GeminiWrapper:
    def __init__(self):
        self.chat = self.Chat()

    class Chat:
        def __init__(self):
            self.completions = self.Completions()

        class Completions:
            def create(self, model, messages, tools=None, tool_choice=None, max_turns=None, temperature=0.7):
                # Clean model name
                model_name = model.split(":")[-1] if model else "gemini-1.5-flash"
                
                # Extract system instruction
                system_instruction = None
                gemini_history = []
                last_user_content = ""
                
                # Separate system message and user/model history
                valid_messages = []
                for msg in messages:
                    if msg.get('role') == 'system':
                        system_instruction = msg.get('content')
                    else:
                        valid_messages.append(msg)
                
                # Convert history
                # Maps openai roles to gemini roles: user->user, assistant->model
                # gemini_history expects [{'role':'user', 'parts':['...']}, ...]
                
                for i, msg in enumerate(valid_messages[:-1]):
                    role = 'user' if msg.get('role') == 'user' else 'model'
                    content = msg.get('content') or ""
                    gemini_history.append({'role': role, 'parts': [content]})
                
                last_msg = valid_messages[-1]
                last_user_content = last_msg.get('content') or ""
                
                # Tools configuration
                genai_tools = tools if tools else None 
                
                # Initialize model
                # Note: function calling is automatically handled if tools are provided
                # enable_automatic_function_calling=True ensures the model executes tools and returns final response
                
                gm = genai.GenerativeModel(model_name, system_instruction=system_instruction, tools=genai_tools)
                
                chat = gm.start_chat(history=gemini_history, enable_automatic_function_calling=True)
                
                # Send message
                # If temperature is specified, valid values for GenerationConfig needed
                # We can pass generation_config to send_message or model init.
                # Model init is better.
                # Actually, can't change temp easily on existing model instance?
                # Re-init model with config
                generation_config = genai.types.GenerationConfig(temperature=temperature)
                gm = genai.GenerativeModel(model_name, system_instruction=system_instruction, tools=genai_tools, generation_config=generation_config)
                chat = gm.start_chat(history=gemini_history, enable_automatic_function_calling=True)
                
                try:
                    response = chat.send_message(last_user_content)
                    content = response.text
                except Exception as e:
                    content = f"Error calling Gemini: {str(e)}"
                    # Try to recover content from exception if possible (blocked response)
                    if hasattr(e, 'response'): 
                        # Some GenAI errors have a response attribute
                        try:
                             if e.response.candidates:
                                  content = e.response.candidates[0].content.parts[0].text
                        except:
                             pass
                    print(f"Gemini API Error: {e}") # Print to stderr/stdout for debugging
                
                # Construct response object
                # Structure: response.choices[0].message.content
                
                message = SimpleNamespace(content=content)
                choice = SimpleNamespace(message=message)
                return SimpleNamespace(choices=[choice])
