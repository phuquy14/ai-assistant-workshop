import json
import os
from google import genai
from google.genai import types
from tools import get_current_weather, calculate_expression, AVAILABLE_FUNCTIONS
from rag_engine import RAGEngine

class GeminiAIEngine:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY chưa được thiết lập trong môi trường!")
        
        self.client = genai.Client(api_key=api_key)
        self.rag = RAGEngine()

    async def generate_chat_stream(self, user_message: str, page_context: dict = None):
        rag_context = self.rag.query_context(user_message)
        
        system_instruction = f"""
        Bạn là một Trợ lý AI Thông minh hỗ trợ người dùng trên Website.
        Thông tin trang web người dùng đang xem:
        - URL: {page_context.get('url', 'N/A') if page_context else 'N/A'}
        - Tiêu đề trang: {page_context.get('title', 'N/A') if page_context else 'N/A'}

        Tri thức nội bộ tra cứu được (RAG):
        {rag_context if rag_context else 'Không có dữ liệu tri thức nội bộ khớp.'}

        Hãy trả lời ngắn gọn, lịch sự, chính xác.
        """

        chat = self.client.chats.create(
            model="gemini-3.5-flash",
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[get_current_weather, calculate_expression],
                temperature=0.7
            )
        )
        
        response = chat.send_message_stream(user_message)

        for chunk in response:
            if chunk.function_calls:
                for fn_call in chunk.function_calls:
                    fn_name = fn_call.name
                    fn_args = fn_call.args
                    
                    yield f"data: {json.dumps({'type': 'tool_call', 'name': fn_name, 'args': fn_args}, ensure_ascii=False)}\n\n"
                    
                    if fn_name in AVAILABLE_FUNCTIONS:
                        tool_result = AVAILABLE_FUNCTIONS[fn_name](**fn_args)
                    else:
                        tool_result = "Lỗi: Không tìm thấy function."

                    follow_up = chat.send_message_stream(
                        [types.Part.from_function_response(
                            name=fn_name,
                            response={'result': tool_result}
                        )]
                    )
                    for follow_chunk in follow_up:
                        if follow_chunk.text:
                            yield f"data: {json.dumps({'type': 'text_delta', 'content': follow_chunk.text}, ensure_ascii=False)}\n\n"
                    return

            if chunk.text:
                yield f"data: {json.dumps({'type': 'text_delta', 'content': chunk.text}, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"