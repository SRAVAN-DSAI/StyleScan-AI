from llama_index.llms.ollama import Ollama
from llama_index.core.llms import ChatMessage, MessageRole

class StyleAgent:
    def __init__(self, model_name="llama3.2:1b"):
        self.llm = Ollama(model=model_name, base_url="http://ollama:11434", request_timeout=300.0)

    def generate_valuation_report(self, predicted_price, similar_items):
        evidence_text = ""
        for i, item in enumerate(similar_items):
            payload = item.payload
            evidence_text += (
                f"{i+1}. {payload.get('product_display_name')} (${payload.get('price')}) \n"
            )

        prompt = (
            f"You are a fashion appraiser. Predicted Price: ${predicted_price:.2f}.\n"
            f"Evidence:\n{evidence_text}\n"
            f"Write a short, professional valuation summary explaining this price."
        )
        return self.llm.complete(prompt).text

    def chat(self, user_query, conversation_history):
        # Convert generic dictionary history to LlamaIndex ChatMessage objects
        llama_messages = []
        for msg in conversation_history:
            role = MessageRole.USER if msg['role'] == 'user' else MessageRole.ASSISTANT
            llama_messages.append(ChatMessage(role=role, content=msg['content']))
        
        # Add current query
        llama_messages.append(ChatMessage(role=MessageRole.USER, content=user_query))
        
        resp = self.llm.chat(llama_messages)
        return resp.message.content